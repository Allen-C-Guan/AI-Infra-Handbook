"""CPU scope from the named entry to the returned tensor or its VJP. No profiler while timing."""
from pathlib import Path
import json,random,platform,statistics,time,sys
import torch as t
import rows
from plan import Plan
from oracle import wide
from extension import load

def make(reps,gap=False):
    q=wide();w=q['c']
    def get(k):return t.tensor(q[k],dtype=t.float32).repeat(reps,1)
    x=get('x')
    if gap:
        padded=t.full((len(x),2*w+1),99.)
        padded[:,1::2]=x;x=padded[:,1::2]
    p=t.tensor([0]+q['lengths']*reps,dtype=t.long).cumsum(0)
    return x,p,get('upstream'),get('y'),get('dx')

def trial(cpp,reps,gap,train,seed):
    x,p,g,y,dx=make(reps,gap)
    rows.checked(x,p);x.requires_grad_(train)
    start=time.perf_counter_ns()
    plan=Plan(x,p,17)
    cost=time.perf_counter_ns()-start
    jobs={'native':lambda:rows.native(x,p),'checked':lambda:rows.real(x,p),
          'custom':lambda:rows.correct(x,p),'composition':lambda:rows.composite(x,p),
          'cached':lambda:plan.apply(x,17),'rebuild':lambda:Plan(x,p,17).apply(x,17)}
    if cpp:jobs['cpp']=lambda:cpp(x,p)
    def run(k):
        result=jobs[k]()
        return result,t.autograd.grad(result,x,g)[0] if train else None
    def once(k,num):
        start=time.perf_counter_ns()
        for _ in range(num):ans,grad=run(k)
        us=(time.perf_counter_ns()-start)/(1000*num)
        assert t.equal(ans,y)and (not train or t.equal(grad,dx))
        return us
    rng=random.Random(seed)
    order=list(jobs);rng.shuffle(order)
    first={k:once(k,1)for k in order}
    for _ in range(3):
        rng.shuffle(order)
        for k in order:once(k,1)
    calls=10 if reps==1 else 3
    us={k:[]for k in jobs};sched=[]
    for j in range(21):
        rng.shuffle(order);sched.append(order.copy())
        for k in order:us[k].append(once(k,calls))
    med={k:statistics.median(v)for k,v in us.items()}
    delta={k:statistics.median([a-b for a,b in zip(us[k],us['checked'])])for k in jobs}
    return dict(seed=seed,train=train,gap=gap,size=x.shape,stride=x.stride(),offset=x.storage_offset(),
        rows=len(p)-1,first=first,plan_first_ns=cost,order=sched,us=us,median=med,delta=delta,calls=calls)

def main(out,seed,path=None):
    t.set_num_threads(1)
    cpp=load(Path(path))if path else None
    runs=[]
    for n,gap in ((1,False),(1,True),(32,False)):
        for train in (False,True):
            q=trial(cpp,n,gap,train,seed+len(runs))
            print(n,gap,train,{k:round(v,2)for k,v in q['median'].items()},flush=True)
            runs.append(q)
    with out.open('x')as f:json.dump(dict(torch=t.__version__,cpu=platform.machine(),
       threads=t.get_num_threads(),warm=3,groups=runs),f,indent=1)
if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]),*sys.argv[3:])
