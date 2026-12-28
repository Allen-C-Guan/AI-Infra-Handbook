"""One factorial comparison. Eager sum-VJPs, forward JVPs and two explicit derivative programs.
Every measured call includes zero_grad, residual, backward, and flattening the gradient.
No optimizer or input generation. The cap constrains saved, non-parameter CPU storage only."""
from pathlib import Path
import json,sys,random,time,statistics
import torch as t
from workload import inputs,trace_request,Ledger,params,T
from tangent import residual

def by_jvp(m,p):
    # All rows take the same direction. This is valid only for pointwise models.
    dx=t.zeros_like(p);dx[:,0]=1
    ds=t.zeros_like(p);ds[:,1]=1
    def first(z):
        return t.func.jvp(m,(z,),(dx,))[1]
    uxx=t.func.jvp(first,(p,),(dx,))[1]
    us=t.func.jvp(m,(p,),(ds,))[1]
    return us-T*uxx

def execute(m,points,name,width,observe=False):
    if name=='engine':
        return trace_request(m,points,policy='immediate',chunk=width,observe=observe)
    log=Ledger(m,observe);m.zero_grad(set_to_none=True);total=None
    with log.scope():
        for k,z in enumerate(points.split(width)):
            log.phase='propagate';log.block=k
            r=by_jvp(m,z) if name=='jvp' else residual(m,z,name=='packed')
            log.phase='loss';l=r.square().sum()/len(points)
            total=l.detach() if total is None else total+l.detach()
            log.phase='backward';l.backward()
            del l,r
    return total,params(m),log.result() if observe else None

def run():
    t.set_num_threads(1);m,x=inputs();ref,grad,_=trace_request(m,x)
    candidates=[(key,w) for key in ('engine','jvp','separate','packed') for w in (40,54,64,160)]
    stats={}
    for key,w in candidates:
        l,g,_=execute(m,x,key,w)
        delta=float((g-grad).abs().max())
        assert delta<1e-10 and abs(float(l-ref))<1e-11
        probe_issue=None
        try:
            l1,g1,obs=execute(m,x,key,w,True)
        except RuntimeError as error:
            if key!='jvp' or 'invalid python storage' not in str(error):raise
            probe_issue=str(error)
            obs=dict(peak=None,nonparam_requests=None)
        else:
            assert float((g1-grad).abs().max())<1e-10 and abs(float(l1-ref))<1e-11
        peak=obs['peak']
        stats[key+'_'+str(w)]=dict(peak=peak,within=peak<=256*1024 if peak is not None else None,
            probe_issue=probe_issue,requests=obs['nonparam_requests'],delta=delta,ms=[])
    rng=random.Random(70702)
    for j in range(15):
        for key,w in rng.sample(candidates,len(candidates)):
            start=time.perf_counter_ns()
            for i in range(3):execute(m,x,key,w)
            if j>=4:stats[key+'_'+str(w)]['ms'].append((time.perf_counter_ns()-start)/3e6)
    for key,r in stats.items():
        r['q']=statistics.quantiles(r['ms'],n=4,method='inclusive')
        print(key,r['peak'],r['within'],r['delta'],r['q'][1])
    return stats
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(run(),indent=1))
