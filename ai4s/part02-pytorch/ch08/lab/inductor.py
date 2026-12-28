"""Optional process. Compile only the explicit Field derivative program, not a nested JVP."""
from pathlib import Path
import torch as t,sys,time,statistics,json,copy,random
from plans import example,run,update,result,compare
from memory import cpu
from tangent7 import residual

def main(out,seed):
    t.set_num_threads(1)
    m,z=example();gold=run(z,m,'full')
    def explicit(p):return residual(m,p.detach(),False)
    def ready(f):return update(m,z,'graph',37,2,f)
    jobs={'reverse':lambda:update(m,z),'explicit':lambda:ready(explicit)}
    init=copy.deepcopy(m.state_dict())
    def once(n):
        m.load_state_dict(init);m.zero_grad(set_to_none=True)
        t0=time.perf_counter_ns();loss=jobs[n]();dt=(time.perf_counter_ns()-t0)/1000
        diff=compare(result(m,loss),gold)
        if not diff['accepted']:raise ValueError(diff)
        return dt,diff
    ts=time.perf_counter_ns()
    f=t.compile(explicit,backend='inductor',fullgraph=True,dynamic=False)
    wrap=time.perf_counter_ns()-ts
    jobs['compiled']=lambda:ready(f)
    cold={k:once(k) for k in jobs}
    samples={n:[]for n in jobs}
    rnd=random.Random(seed);order=list(jobs);steps=[]
    for j in range(23):
        rnd.shuffle(order)
        if j>=2:steps.append(order.copy())
        for n in order:
            us,_=once(n)
            if j>=2:samples[n].append(us)
    obs={}
    for k,fn in [('reverse',None),('explicit',explicit),('compiled',f)]:
        m.load_state_dict(init)
        data,got=cpu(m,z,'graph' if fn else 'full',37,2,fn)
        assert compare(got,gold)['accepted']
        obs[k]=data
    log=dict(torch=t.__version__,seed=seed,cold=cold,wrapper_ns=wrap,order=steps,us=samples,
           median={k:statistics.median(v)for k,v in samples.items()},memory=obs)
    with out.open('x')as f:json.dump(log,f,indent=1)
    print(log['median'],{k:v['peak']for k,v in obs.items()})
if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
