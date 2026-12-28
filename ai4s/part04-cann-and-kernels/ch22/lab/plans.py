"""LRU predictions and measured request streams. A cached entry never holds the latest spectrum."""
from clocks import *
from collections import OrderedDict
from contextlib import contextmanager

class PlanKey(NamedTuple):
    device:str
    direction:str
    dtype:str
    length:int
    lines:int
    step:int
    distance:int
    out_step:int
    out_distance:int
    inplace:bool=False

def key(x):
    # 2D batches with affine spacing. Output layout is part of this example's contract.
    assert x.ndim==2
    b,n=x.shape
    return PlanKey(str(x.device),'r2c',str(x.dtype),n,b,*reversed(x.stride()),1,n//2+1)

class Cache:
    def __init__(self,capacity):
        if capacity<1:raise ValueError('positive capacity required')
        self.capacity=capacity
        self.plans=OrderedDict()
    def get(self,k,make):
        hit=k in self.plans
        if hit:
            self.plans.move_to_end(k)
        else:
            entry=make(k)
            if len(self.plans)==self.capacity:self.plans.popitem(last=False)
            self.plans[k]=entry
        return self.plans[k],hit
def predict(lengths,capacity,build=40,execute=5):
    # Only the length varies in this replay. Both prices are hypothetical.
    c=Cache(capacity)
    hit=[];after=[]
    for n in lengths:
        _,flag=c.get(n,lambda q:q)
        hit.append(flag);after.append(list(c.plans))
    misses=len(hit)-sum(hit)
    return dict(hit=hit,after=after,misses=misses,build=build,execute=execute,
                cost=misses*build+len(lengths)*execute)

def stream(tag):
    a,b,c=480,512,513
    return {'cycle':[a,b,c]*6,'group':[a]*6+[b]*6+[c]*6,
            'same':[b]*18,'reuse':[a,b,a,c,a,b]*3}[tag]
def toy():
    x=t.zeros(8,512);x[:,1]=1
    y=t.roll(x,1,dims=-1);f=t.fft.rfft(x);g=t.fft.rfft(y)
    # Accept even and odd; half-length alone is not a plan key.
    odd=t.zeros(8,513)
    cases=[x,y,x.t().contiguous().t(),odd]
    memo=Cache(2)
    results=[memo.get(key(z),lambda k:k.length) for z in cases]
    rows={f'{s}_{cap}':predict(stream(s),cap)for s in ('cycle','group','same','reuse') for cap in (2,3)}
    return dict(keys=[key(z)._asdict()for z in cases],lookup=results,
                old_error=(f-g).abs().max().item(),mag_error=(f.abs()-g.abs()).abs().max().item(),
                schedule=rows)

@contextmanager
def cachebox(wait):
    from torch_npu.npu.backends import fft_plan_cache as c
    old=c.max_size
    try:
        wait();c.clear()
        yield c
    finally:
        wait();c.clear();c.max_size=old

def path(dev,wait,c):
    x=t.randn(2,4,512,generator=t.Generator().manual_seed(191)).to(dev).requires_grad_()
    h=x.detach().clone();v=t.ones((2,4,257),dtype=t.complex64).to(dev)
    other=x.detach()[:1].transpose(1,2).contiguous().transpose(1,2)
    obs=[]
    def visit(name,fn):
        before=c.size
        y,dt=timed(fn,wait)
        obs.append(dict(name=name,elapsed=dt,before=before,after=c.size,result=stamp(y)))
        return y
    wait();c.clear();c.max_size=10
    r=visit('R',lambda:t.fft.rfft(x,norm='ortho'))
    i=visit('I',lambda:t.fft.irfft(r,n=512,norm='ortho'))
    visit('dI',lambda:t.autograd.grad(i,r,h)[0])
    visit('dR',lambda:t.autograd.grad(r,x,v)[0])
    m=visit('layout',lambda:t.fft.rfft(other))
    diff(m,t.fft.rfft(other.cpu().double()))
    q=visit('length',lambda:t.fft.rfft(other,n=513))
    diff(q,t.fft.rfft(other.cpu().double(),n=513))
    return obs

def main(root,dev,wait,seed):
    sim=toy()
    if dev=='cpu':return dict(toy=sim)
    sizes=(480,512,513)
    g=t.Generator().manual_seed(487)
    ref={n:[t.randn(2,4,n,generator=g)for i in range(3)] for n in sizes}
    gold={n:[t.fft.rfft(x.double(),norm='ortho')for x in seq] for n,seq in ref.items()}
    data={n:[x.to(dev)for x in seq]for n,seq in ref.items()}
    def case(s,cap,c):
        seq=stream(s)
        counts={n:0 for n in sizes}
        ids=[]
        for n in seq:
            ids.append((n,counts[n]%3));counts[n]+=1
        wait();c.clear();c.max_size=cap;assert c.size==0
        rows=[];err=[];answers=[]
        for n,j in ids:
            x=data[n][j]
            y,dt=timed(lambda:t.fft.rfft(x,norm='ortho'),wait)
            rows.append([n,j,c.size,*dt]);answers.append(y)
        for (n,j),y in zip(ids,answers):
            err.append(diff(y,gold[n][j])[0])
        return dict(rows=rows,max_error=max(err))
    with cachebox(wait) as c:
        default=c.max_size
        trail=path(dev,wait,c)
        for z in data.values():
            for x in z:t.fft.rfft(x,norm='ortho')
        wait()
        order=[];tests={k:[]for k in sim['schedule']}
        rng=random.Random(seed)
        for i in range(9):
            names=list(tests);rng.shuffle(names);order.append(names)
            for name in names:
                s,p=name.split('_')
                tests[name].append(case(s,int(p),c))
        wait();c.clear()
    return dict(toy=sim,default=default,trail=trail,tests=tests,order=order,
                inputs={n:[info(x) for x in seq] for n,seq in ref.items()})
if __name__=='__main__':serial(main)
