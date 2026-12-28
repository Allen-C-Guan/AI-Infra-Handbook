"""Latency from a device-resident request to the last private output. No traffic model."""
from collections import deque,Counter
from time import perf_counter_ns as now
from torch.utils._python_dispatch import TorchDispatchMode
from requests38 import block,t
import hashlib,random

class Count(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.trace=[]
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        self.trace.append(str(func))
        return func(*args,**(kwargs or {}))

def direct(x,d,steps):
    for _ in range(steps):x=block(x,d)
    return x

def adapt(x,d,steps,unit,execute):
    queue=deque([(0,x)])
    while queue:
        start,old=queue.popleft()
        if start+unit>steps:raise ValueError('plan crosses delivery boundary')
        y=execute(old,d)
        if start+unit==steps:return y
        queue.append((start+unit,y))

class Static:
    def __init__(self,x,d,unit,graph):
        self.x=t.empty_like(x)
        self.d=t.empty_like(d)
        self.calls=0
        self.unit=unit
        self.plan=None
        if graph:
            self.stream=t.npu.current_stream()
            self.x.copy_(x)
            self.d.copy_(d)
            for _ in range(3):self.output=self.forward()
            self.stream.synchronize()
            self.plan=t.npu.NPUGraph()
            with t.npu.graph(self.plan,stream=self.stream):self.output=self.forward()
            self.stream.synchronize()

    def forward(self):
        self.calls+=1
        return direct(self.x,self.d,self.unit)

    def play(self,x,d,private=True,refresh=True):
        for a,b in [(self.x,x),(self.d,d)]:
            if a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device or not b.is_contiguous():
                raise ValueError('incompatible field')
        if self.plan is not None and self.stream!=t.npu.current_stream():raise ValueError('wrong stream')
        self.x.copy_(x)
        if refresh:self.d.copy_(d)
        if self.plan is not None:self.plan.replay()
        else:self.output=self.forward()
        return self.output.clone() if private else self.output

def inputs(dev,seed,n,steps):
    # Exactly representable dyadic fractions. Reference uses a closed form on CPU.
    rnd=t.Generator().manual_seed(seed)
    x=t.randint(-8,9,(2,n),generator=rnd).float()
    d=t.randint(1,5,(1,n),generator=rnd).float()
    d=t.cat((d,-d))
    def expected(x,d):
        return (x.double()*2**(-steps)+d.double()*(2-2**(1-steps))).float()
    return [(x0.to(dev),d0.to(dev),expected(x0,d0))for x0,d0 in [(x,d),(x,2*d),(-x,d)]]

def sha(x):return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()
def bench(dev,seed,n,steps):
    data=inputs(dev,seed,n,steps)
    npu=dev!='cpu'
    sync=t.npu.synchronize if npu else lambda:None
    jobs={'direct':lambda x,d:direct(x,d,steps),'adapt':lambda x,d:adapt(x,d,steps,1,block)}
    meta={'direct':[0,0],'adapt':[steps,0]}
    costs={};plans={};bad={}
    for name,unit,graph in [('copy',1,False),('split',1,True),('whole',steps,True)]:
        if graph and not npu:continue
        sync()
        base=t.npu.memory_allocated()if npu else None
        start=now()
        p=Static(*data[0][:2],unit,graph)
        sync()
        costs[name]=[(now()-start)/1000,t.npu.memory_allocated()-base if npu else None]
        plans[name]=p
        jobs[name]=lambda x,d,p=p:adapt(x,d,steps,p.unit,p.play)
        meta[name]=[steps//unit,3*steps//unit*2*n*4]
        a,b,c=data
        hold=p.play(*a[:2],private=False)
        private=hold.clone()
        previous=p.play(*b[:2],refresh=False)
        fresh=p.play(*b[:2])
        bad[name]=dict(stale_equal=t.equal(private,previous),max_error=(previous-fresh).abs().max().item(),
                       borrowed_equal=t.equal(hold,fresh),private_equal=t.equal(private,fresh))
        assert bad[name]['stale_equal'] and not bad[name]['private_equal']
        assert bad[name]['borrowed_equal']==graph
        try:p.play(a[0][:,:-1],a[1])
        except ValueError:pass
        else:raise AssertionError()
    if npu:
        # Same whole graph, identical transfers, no queue at all.
        jobs['runner']=plans['whole'].play
        meta['runner']=[0,3*2*n*4]
    def peak():
        return t.npu.max_memory_allocated()-base if npu else None
    def measure(key,idx):
        nonlocal base
        x,d,control=data[idx]
        fn=jobs[key]
        sync()
        if npu:
            base=t.npu.memory_allocated()
            t.npu.reset_peak_memory_stats()
        a=now()
        value=fn(x,d)
        b=now()
        sync()
        c=now()
        high=peak()
        assert t.equal(value.cpu(),control),(key,idx)
        return [(b-a)/1e3,(c-a)/1e3,high]
    rng=random.Random(seed*100+n+steps)
    order=list(jobs)
    rng.shuffle(order)
    first={k:measure(k,0)for k in order}
    samples={k:[]for k in jobs}
    rounds=[]
    for j in range(-3,27):
        rng.shuffle(order)
        if j>=0:rounds.append(order[:])
        for k in order:
            v=measure(k,j%3)
            if j>=0:samples[k].append(v)
    counts={}
    for k,fn in jobs.items():
        with Count()as mode:y=fn(*data[0][:2])
        assert t.equal(y.cpu(),data[0][2])
        counts[k]=dict(Counter(mode.trace))
    return dict(n=n,steps=steps,reference=[sha(a[2])for a in data],meta=meta,setup=costs,bad=bad,first=first,
        warm=3,rounds=rounds,samples=samples,dispatch=counts,calls={k:p.calls for k,p in plans.items()})

def all_jobs(dev,seed):
    results={}
    for n in [32,65536,1048576]:
        for steps in [2,8]:
            results[f'{n}x{steps}']=bench(dev,seed,n,steps)
    return results
