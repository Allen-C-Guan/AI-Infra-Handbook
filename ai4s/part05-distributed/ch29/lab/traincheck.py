"""Check for observer-induced lifetimes, then time the same computation without retaining tensors."""
from adjoint import *
import gc,weakref

class Unsafe(list):
    unsafe_demo=True

def run(i,n,dev,p,seed,sync):
    assert n==2
    x,_,_=data(32,8192,seed)
    g1,g2,_=data(32,8192,seed+1)
    inputs=[a.chunk(2)[i].to(dev)for a in (x,g1,g2)]
    def one(k,kind,save='off',observe=False):
        x,a,b=inputs
        u=x.detach().requires_grad_()
        y,z=train(u,i,k,kind,Unsafe() if save=='raw' else [] if save=='detached' else None)
        d=t.autograd.grad((y,z),u,(a,b))[0]
        if observe:return weakref.ref(u)
        return y.detach(),z.detach(),d
    def used():
        sync()
        return t.npu.memory_allocated()if dev!='cpu'else 0
    lifetime=[]
    for flag in ('off','raw','detached','off'):
        one(1,'pair');sync()
        gc.collect()
        gc.disable()
        try:
            start=used()
            refs=[]
            levels=[]
            for _ in range(6):
                refs.append(one(1,'pair',flag,True))
                levels.append([used()-start,sum(r() is not None for r in refs)])
            gc.collect()
            after=[used()-start,sum(r() is not None for r in refs)]
        finally:gc.enable()
        lifetime.append(dict(keep=flag,levels=levels,after=after))
    def task(k,kind):return lambda:one(k,kind)
    jobs={kind+str(k):task(k,kind)for k in (1,2)for kind in ('pair','all')}
    gc.collect()
    ts=clocks(jobs,sync,seed,19 if dev!='cpu'else 9,4)
    truth=[v.chunk(2)[i]for v in reference(x,g1,g2)]
    answers={k:[equal(z,v)for z,v in zip(fn(),truth)]for k,fn in jobs.items()}
    gc.collect();sync()
    result=dict(times=ts,match=answers,input=[stamp(x)for x in inputs],peak=measure(jobs,sync)if dev!='cpu'else {})
    return dict(lifetime=lifetime,cases={'train':result},program=sha(Path(__file__).read_bytes()))
if __name__=='__main__':trial(run)
