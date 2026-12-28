"""Each worker owns a slab next to one interface. Deliver both frames."""
from world import *
from wire import Borrow,Flight
from strip import edges
from contextlib import nullcontext
import numpy as np

def step(u):
    return t.add(u[:-2]+u[2:],u[1:-1],alpha=6)*0.125

def apply(x,z,r):
    return step(t.cat((z,x,x[-1:]) if r else (x[:1],x,z)))

def sendpart(x,r,size):
    return x[:size] if r else x[-size:]

def expand(x,z,r):
    # After the first computation only the inner received row is still valid.
    tmp=apply(x,z,r)
    y=tmp[1:] if r else tmp[:-1]
    return y,apply(y,sendpart(tmp,r,1),r)

def half(x,r):
    return step(t.cat((x,x[-1:]) if r else (x[:1],x)))

def finish(x,c,h,r):
    strip=step(t.cat((h,x[:2]) if r else (x[-2:],h)))
    return t.cat((strip,c) if r else (c,strip))

def two_frames(x,r,job,trace=False):
    def mark(i,tag):
        if not trace:return nullcontext()
        return t.profiler.record_function(f'segment/{i}/{tag}')
    k=2 if job in ('wide','view2','all2') else 1
    kind='all' if job in ('all','all2') else 'pair'
    def one(a,i):
        with mark(i,'post'):
            op=Flight(sendpart(a,r,k),k,r,kind,pack=job not in ('alias','view2'))
        if job=='late':
            with mark(i,'core'):core=half(a,r)
        with mark(i,'join'):
            z=op.wait()
        if job=='early':
            with mark(i,'core'):core=half(a,r)
        with mark(i,'rest'):
            if job in ('early','late'):return finish(a,core,z,r)
            if k==2:return expand(a,z,r)
            return apply(a,z,r)
    if k==2:return one(x,0)
    y=one(x,0)
    return y,one(y,1)

def data(h,c,seed):
    rng=np.random.default_rng(seed)
    all_x=rng.integers(-23,24,(h*2,c),dtype=np.int16).astype('f')
    y=edges(all_x)
    return [t.from_numpy(s)for s in (all_x,y,edges(y))]

def make(x,r):
    return {k:(lambda k=k:two_frames(x,r,k))for k in ('whole','early','late','wide','alias','all','view2','all2')}

def run(i,n,dev,p,seed,sync):
    cases={}
    sizes=[(5,16384),(32,16384),(256,16384),(32,256),(32,131072)]
    for height,width in sizes:
        tag=f'{height}x{width}'
        x,a,b=[z.chunk(2)[i]for z in data(height,width,seed)]
        local=x.to(dev);jobs=make(local,i)
        # No timing of the independent oracle. A fresh process runs the first case.
        times=clocks(jobs,sync,seed+height+width,25 if dev!='cpu' else 11,warm=5)
        result={}
        for k,f in jobs.items():
            v,w=f();sync()
            result[k]=dict(first=equal(v,a),second=equal(w,b),
                storage=[q.untyped_storage().nbytes() for q in (v,w)])
        cases[tag]=dict(times=times,input=stamp(x),match=result,
            peak=measure(jobs,sync)if dev!='cpu' else {})
    return dict(cases=cases)
if __name__=='__main__':trial(run)
