"""Track observable saved owners, dispatch events, and allocator deltas in separate calls."""
import sys,copy,gc,json,collections,hashlib
from pathlib import Path
import torch as t
from torch.profiler import profile,ProfilerActivity
from plans import example,update,result,compare,run
from baseline7 import Ledger,trace_request
def cpu(m,z,kind,width,order,fn=None,save=False):
    m.zero_grad(set_to_none=True);gc.collect()
    with profile(activities=[ProfilerActivity.CPU],record_shapes=False,profile_memory=True)as prof:
        loss=update(m,z,kind,width,order,fn)
    check=result(m,loss)
    rows=[(a.start_ns(),a.nbytes())for a in prof.profiler.kineto_results.events()
          if a.name()=='[memory]'and a.nbytes()]
    rows.sort(key=lambda x:x[0])
    ds=[n for _,n in rows]
    live=peak=0
    for delta in ds:
        live+=delta
        assert live>=0,(kind,live)
        peak=max(peak,live)
    functions=collections.Counter(v.name for v in prof.events())
    nodes={k:v for k,v in functions.items()if k.startswith('autograd::engine::evaluate_function:')}
    counts={k:functions[k]for k in ['aten::tanh','aten::tanh_backward','aten::mm','aten::addmm','aten::cos','aten::sin']}
    data=dict(peak=peak,net=live,positive=sum(x for x in ds if x>0),events=len(ds),
              engine=sum(nodes.values()),ops=counts)
    if save:data.update(deltas=ds,engine_events=nodes)
    return data,check

def saved(m,z,kind,width,order):
    ledger=Ledger(m,True);ledger.phase='update'
    visits=[]
    def mark(layer,args):
        visits.append(len(args[0]))
    h=m.register_forward_pre_hook(mark)
    try:
        with ledger.scope():
            loss=update(m,z,kind,width,order)
        q=ledger.result()
    finally:h.remove()
    return dict(peak=q['peak'],calls=q['nonparam_requests'],visits=visits),result(m,loss)

def audit(m,z):
    total,grad,info=trace_request(m,z,observe=True)
    by_key=collections.defaultdict(list);keep={}; reads=collections.defaultdict(list)
    for j,e in enumerate(info['events']):
        if e['kind']=='read':reads[e['ticket']].append([j+1,e['phase'],e['node']])
    for j,e in enumerate(info['events']):
        k=e['ticket']
        if e['kind']=='pack'and not e['parameter']:
            by_key[tuple(e['shape'])].append(e)
            keep[k]=[j+1,e]
        elif e['kind']=='drop':keep.pop(k,None)
        if j+1==info['peak_at']['ordinal']:at_peak=dict(keep)
        if e['phase']=='loss':at_loss=dict(keep)
    def owners(held):
        d={}
        for k,(when,e) in held.items():
            u=d.setdefault(e['storage'],dict(bytes=e['storage_bytes'],tickets=[]))
            u['tickets'].append(dict(key=k,when=when,shape=e['shape'],built=e['phase'],reads=reads[k]))
        return d
    groups={str(k):len(v)for k,v in by_key.items()}
    peaks=owners(at_peak);late=owners(at_loss)
    assert sum(x['bytes']for x in peaks.values())==info['peak']
    return dict(loss=total.item(),gradient=hashlib.sha256(grad.numpy().tobytes()).hexdigest(),
        groups=groups,peak=peaks,at_loss=late,marks=info['marks'])

def main(out):
    t.set_num_threads(1)
    m,z=example();want=run(z,m,'full')
    reference=audit(copy.deepcopy(m),z);r={}
    kinds='full deferred immediate model region no_rng checkpoint_blocks select reencode jvp cut wrong reentrant'.split()
    for label in kinds:
        try:q=run(z,m,label)
        except Exception as err:
            if label not in ('reentrant','select','region'):raise
            r[label]=dict(failed=str(err).splitlines()[0]);print('failed',label,r[label]);continue
        diff=compare(q,want)
        assert diff['accepted']==(label not in ('cut','wrong')), (label,diff)
        data,check=cpu(copy.deepcopy(m),z,label,37,2,save=True)
        assert compare(check,q)['accepted']
        if label=='jvp':vis=None
        else:
            vis,check=saved(copy.deepcopy(m),z,label,37,2)
            assert compare(check,q)['accepted']
        r[label]=dict(**diff,memory=data,outer=vis)
        print(label,vis,{k:v for k,v in data.items()if k not in ('deltas','engine_events')},flush=True)
    with out.open('x')as f:json.dump(dict(torch=t.__version__,old=reference,runs=r),f,indent=1)
if __name__=='__main__':main(Path(sys.argv[1]))
