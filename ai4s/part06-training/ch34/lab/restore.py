"""Save one sharded step and load in new workers. Check a real continuation and a weights-only control."""
from shard import *
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict,set_state_dict,get_model_state_dict,set_model_state_dict

def init(model,opt):
    m,o=get_state_dict(model,opt)
    return dict(model=m,optim=o)
def mutate(model):
    with t.no_grad():
        for p in model.parameters():p.zero_()
def advance(model,opt,ids,dev,j):
    opt.zero_grad(set_to_none=True)
    z=model(t.cat([input_for(i)/j for i in ids],0).to(dev))
    loss=z.square().sum()/len(ids)
    loss.backward();opt.step()
    return z
def stage(i,n,dev,p,seed,sync):
    full=n==1
    data=gold(2,2)
    mode=sys.argv[4]
    folder=Path(sys.argv[5])
    model=matrices([3,4,2],dev)
    if not full:model=wrap(model,mesh(dev,n),'split')
    opt=optimizer(model)
    history=[]
    log=Ledger()
    def tick(k):
        sync();history.append(dict(at=k,live=log.model(model,opt),allocation=counters(dev)))
        if dev!='cpu':t.npu.reset_peak_memory_stats()
    if dev!='cpu':t.npu.reset_peak_memory_stats()
    ids=list(range(2)) if full else [i]
    tick('constructed')
    if mode=='write':
        z=advance(model,opt,ids,dev,1)
        tick('step1')
        opt.zero_grad(set_to_none=True)
        fields=init(model,opt);tick('state_created')
        dcp.save(fields,checkpoint_id=folder)
        del fields
        tick('saved')
    elif mode=='read':
        mutate(model)
        tick('before_template')
        fields=init(model,opt)
        tick('template')
        template_step=[float(opt.state[q]['step'])for q in model.parameters()]
        dcp.load(fields,checkpoint_id=folder,no_dist=full)
        tick('loaded')
        set_state_dict(model,opt,model_state_dict=fields['model'],optim_state_dict=fields['optim'])
        del fields
        tick('installed')
    else:raise KeyError(mode)
    first=compare(i,n,model,opt,data[0])
    z=advance(model,opt,ids,dev,2);tick('step2')
    second=compare(i,n,model,opt,data[1])
    t.testing.assert_close(z.detach().cpu(),t.cat([data[1]['outputs'][k]for k in ids]),rtol=3e-5,atol=2e-5)
    result=dict(history=history,one=first,two=second,second_output=z.detach().cpu().tolist())
    if mode=='read':
        result['template_step']=template_step
        # Explicitly missing optimizer restore. Model weights come from the same checkpoint.
        bad=matrices([3,4,2],dev)
        if not full:bad=wrap(bad,mesh(dev,n),'split')
        mutate(bad)
        missing=optimizer(bad)
        part={'model':get_model_state_dict(bad)}
        dcp.load(part,checkpoint_id=folder,no_dist=full)
        set_model_state_dict(bad,part['model'])
        bad_out=advance(bad,missing,ids,dev,2)
        t.testing.assert_close(bad_out,z,rtol=3e-5,atol=2e-5)
        get=lambda p:p.to_local() if hasattr(p,'to_local')else p
        error=max(float((get(p)-get(b)).detach().abs().max())for p,b in zip(model.parameters(),bad.parameters()))
        assert error>1e-4
        result.update(missing_gap=error,missing_step=[int(missing.state[p]['step'])for p in bad.parameters()])
    return result
if __name__=='__main__':
    if sys.argv[1]=='one':
        # Use plain model parameters on a single CPU process, no distributed initialization.
        folder=sys.argv[2];out=sys.argv[3]
        sys.argv=['restore.py',None,None,None,'read',folder]
        save(out,stage(0,1,'cpu',None,None,lambda:None))
    else:trial(stage)
