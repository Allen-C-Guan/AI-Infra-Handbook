"""First calls and paired randomized CPU repeats. No profiler in these timings."""
from pathlib import Path
import statistics,random,json,time,sys,platform,os
import torch,numpy as np
from message import Message,features,edges,reference,capacity

def stats(x):
    return statistics.quantiles(x,n=4,method='inclusive')

def paired(base,test):
    diff=np.array(base)-np.array(test)
    idx=np.random.default_rng(311).integers(0,len(diff),size=(5000,len(diff)))
    ci=np.quantile(np.median(diff[idx],axis=1),[.025,.975])
    return dict(median_us=float(np.median(diff)),interval_us=ci.tolist(),
                wins=int((diff>0).sum()))

def clock(fn,n):
    start=time.perf_counter_ns()
    for _ in range(n):fn()
    return (time.perf_counter_ns()-start)/(1000*n)

def bench(cases,reps,seed,rounds=21):
    # Cases prepared before entry. Unprofiled main timing.
    start={k:clock(fn,1)for k,fn in cases.items()}
    for i in range(4):
        for f in cases.values():f()
    rng=random.Random(seed);raw={k:[]for k in cases};orders=[]
    for r in range(rounds):
        order=rng.sample(list(cases),len(cases));orders.append(order)
        for k in order:raw[k].append(clock(cases[k],reps))
    return dict(first=start,reps=reps,orders=orders,raw_us=raw,q_us={k:stats(v)for k,v in raw.items()})

def shapes():
    out=[]
    model=Message()
    for n,d in [(512,16),(512,64),(512,16),(513,16),(512,64)]:
        x,w=features(n,d)
        ij=edges(n,8,'sorted')
        out.append(dict(n=n,d=d,us=clock(lambda:model(x,ij,w,'cat'),1)))
    return out

def trial(d,n=512,k=8):
    block=Message()
    x,w=features(n,d)
    cases={};pairs={}
    for order in ('sorted','random'):
        ij=edges(n,k,order)
        for mode in ('cat','split'):
            cases[order+'_'+mode]=lambda ij=ij,m=mode:block(x,ij,w,m)
    b=bench(cases,8 if d==16 else 3,300+d)
    ref=reference(x.double(),w.double(),k)
    err={name:float((fn().double()-ref).abs().max())for name,fn in cases.items()}
    assert max(err.values())<1e-5
    for a,c in [('sorted_cat','sorted_split'),('random_cat','random_split'),
                ('random_cat','sorted_cat'),('random_split','sorted_split')]:
        pairs[a+'-'+c]=paired(b['raw_us'][a],b['raw_us'][c])
    b.update(n=n,k=k,d=d,err=err,pairs=pairs)
    return b

def hook(d=16,n=64,k=4):
    x,w=features(n,d);ij=edges(n,k,'sorted')
    models={k:Message()for k in ('plain','shape','scalar')}
    notes=[None,None]
    def shape(m,a,y):notes[0]=tuple(y.shape)
    def scalar(m,a,y):notes[1]=y.sum().item()
    hs=[models['shape'].register_forward_hook(shape),models['scalar'].register_forward_hook(scalar)]
    try:
        cases={name:lambda m=m:m(x,ij,w,'cat')for name,m in models.items()}
        data=bench(cases,40,719)
        assert notes[0]==(n,d) and notes[1] is not None
        for fn in cases.values():torch.testing.assert_close(fn(),cases['plain'](),rtol=0,atol=0)
        data['overhead']={k:paired(data['raw_us'][k],data['raw_us']['plain']) for k in ('shape','scalar')}
        return data
    finally:
        for h in hs:h.remove()

def main():
    torch.set_num_threads(1)
    out=dict(units='us/call',torch=torch.__version__,git=torch.version.git_version,
             arch=platform.machine(),python=platform.python_version(),threads=torch.get_num_threads(),
             numpy=np.__version__,cpu_count=len(os.sched_getaffinity(0)))
    with torch.inference_mode():
        out.update(shape_sequence=shapes(),trials=[trial(d)for d in (16,64)],hooks=hook())
    with Path(sys.argv[1]).open('x')as f:json.dump(out,f,indent=1)
    for b in [*out['trials'],out['hooks']]:print({k:round(v[1],2)for k,v in b['q_us'].items()})
if __name__=='__main__':main()
