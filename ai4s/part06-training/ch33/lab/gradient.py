"""Same four observations. Change the assignment, reducer or accumulation window."""
from objective import *
from world import trial,dist
from torch.nn.parallel import DistributedDataParallel as DDP
from contextlib import nullcontext
def reduction(state,bucket):
    v=bucket.buffer()
    # Diagnostic hook. Blocking and host copies are intentional; timing uses unmodified DDP.
    record=dict(step=state['step'],bucket=bucket.index(),before=v.detach().cpu().tolist())
    dist.all_reduce(v,group=state['group'])
    if state['mean']:v.div_(dist.get_world_size(state['group']))
    record.update(after=v.detach().cpu().tolist())
    state['events'].append(record)
    result=t.futures.Future()
    result.set_result(v)
    return result

def setup(dev,reducer='default'):
    module=Head(dev)
    group=dist.group.WORLD
    model=DDP(module,process_group=group,broadcast_buffers=False)
    state=dict(step=0,mean=reducer!='sum',events=[],group=group)
    if reducer!='default':model.register_comm_hook(state,reduction)
    return model,state

def physical(model,state,dev,shards,mode,scale,sync='last',multiplier=2.,mask=None):
    param=model.module.bias
    with t.no_grad():param.zero_()
    model.zero_grad(set_to_none=True)
    state['events'].clear()
    pieces=[chunk(ids,mode,dev,mask[j]if mask else None)for j,ids in enumerate(shards)]
    d=sum(z[2].sum() for z in pieces)
    total=d.clone()
    dist.all_reduce(total)
    if total.item()==0:raise ValueError('Empty step has a separate policy')
    report=[];local=0.
    for j,(x,y,a) in enumerate(pieces):
        state['step']=j
        early=j<len(shards)-1
        with (model.no_sync()if sync=='last'and early else nullcontext()):
            out=model(x)
            num=(a*(out-y).square()).sum()*.5
            if scale=='local':loss=num/a.sum().clamp_min(1)/len(shards)
            elif scale=='micro':
                count=a.sum();dist.all_reduce(count)
                loss=num*multiplier/count.clamp_min(1)/len(shards)
            elif scale=='none':loss=num/total
            elif scale=='global':loss=num*multiplier/total
            else:raise KeyError(scale)
            with (model.no_sync()if sync=='back_only'and early else nullcontext()):
                loss.backward()
        local+=num.detach().item()
        report.append(dict(ids=shards[j],mass=a.sum().item(),value=num.detach().item(),
            factor_loss=loss.detach().item(),grad=param.grad.item(),
            calls=len(state['events'])))
    grad=param.grad.item()
    with t.no_grad():param.add_(param.grad,alpha=-rate)
    return dict(mode=mode,scale=scale,sync=sync,multiplier=multiplier,reducer_mean=state['mean'],
        parts=report,mass=d.item(),total=total.item(),numerator=local,grad=grad,
        after=param.item(),events=state['events'].copy())

def adaptive(model,dev,ids,mode,policy):
    param=model.module.bias
    with t.no_grad():param.zero_()
    model.zero_grad(set_to_none=True)
    x,y,a=chunk(ids,mode,dev)
    v=model(x)
    gate=t.tensor([j==0 for j in ids],dtype=t.float32,device=dev)
    w=a*t.exp(-v*speed[mode]*gate)
    if policy=='frozen':w=w.detach()
    den=w.sum();num=.5*(w*(v-y).square()).sum()
    report=t.stack([num.detach(),den.detach()])
    dist.all_reduce(report)
    n,d=report.unbind()
    if policy=='exact':surrogate=2*(num-(n/d)*den)/d
    else:surrogate=2*num/d
    surrogate.backward()
    expected=formula(mode)
    key=dict(exact=expected['gradient'],frozen=expected['frozen'],constant=expected['dn']/expected['d'])[policy]
    assert near(param.grad.item(),key)
    return dict(value=float(n/d),local=float(surrogate.detach()),grad=param.grad.item(),assumed=policy)
def empty(model,dev,rank,policy):
    param=model.module.bias
    with t.no_grad():param.fill_(1.)
    optim=t.optim.AdamW(model.parameters(),lr=.01,weight_decay=.1,foreach=False)
    def state():
        q=optim.state[param]
        return [param.item(),q['step'].item(),q['exp_avg'].item(),q['exp_avg_sq'].item()]
    optim.zero_grad(set_to_none=True)
    model(t.ones(1,device=dev)).square().sum().backward()
    optim.step()
    before=state()
    optim.zero_grad(set_to_none=True)
    d=t.zeros(1,device=dev)
    dist.all_reduce(d)
    if not d.item() and policy=='skip':
        after=state();assert before==after
    else:
        (model(t.ones(1,device=dev)).sum()*0).backward()
        optim.step()
        after=state();assert after[0]!=before[0]and after[1]==before[1]+1
    return dict(before=before,after=after,mass=d.item())
def run(i,n,dev,path,seed,sync):
    assert n==2
    group=dist.group.WORLD
    base=[[0],[1,2,3]]
    mixed=[[0,1],[2,3]]
    micro=[[[0],[]],[[1,2],[3]]]
    models={k:setup(dev,k) for k in ['default','mean','sum']}
    reports={}
    def audit(tag,ids,mode='site',scale='global',reducer='default',timing='last',p=2.,masks=None,want=None):
        model,state=models[reducer]
        q=physical(model,state,dev,ids,mode,scale,timing,p,masks)
        expected=formula(mode)['gradient'] if want is None else want
        assert near(q['grad'],expected),(tag,expected,q)
        assert near(q['after'],-rate*expected)
        reports[tag]=q
    for mode in weights:
        audit(mode,[base[i]],mode)
        audit(mode+'_mixed',[mixed[i]],mode)
    audit('wrong',[base[i]],scale='local',want=-1.5)
    audit('lucky',[mixed[i]],scale='local')
    audit('no_world',[base[i]],scale='none',want=.375)
    audit('sum_wrong',[base[i]],reducer='sum',want=1.5)
    audit('sum',[base[i]],reducer='sum',p=1.)
    audit('mean',[base[i]],reducer='mean')
    audit('micro',[*micro[i]],scale='micro',want=1.5)
    for reducer in ('default','mean'):
        for place in ('last','all','back_only'):
            audit(reducer+'_'+place,micro[i],reducer=reducer,timing=place)
    audit('empty_rank',[[0,1,2,3]if i==0 else []],reducer='mean')
    audit('pad_mask',[[0,1,2,3]if i==0 else [0]],masks=[[1]*4 if i==0 else [0]])
    audit('pad_wrong',[[0,1,2,3]if i==0 else [0]],want=-.6)
    import random
    permutations=[]
    for j in range(8):
        order=list(range(4))
        random.Random(seed+13*j).shuffle(order)
        cut=1+j%3
        ids=[order[:cut],order[cut:]][i]
        audit('permutation'+str(j),[ids],mode='area')
        permutations.append(dict(order=order,cut=cut))
    ad={k+'/'+p:adaptive(models['default'][0],dev,base[i],k,p)for k in speed for p in ['exact','frozen','constant']}
    zeros={k:empty(models['default'][0],dev,i,k)for k in ('skip','advance')}
    return dict(group=dist.get_process_group_ranks(group),tests=reports,variable=ad,permutations=permutations,zeros=zeros)
if __name__=='__main__':trial(run)
