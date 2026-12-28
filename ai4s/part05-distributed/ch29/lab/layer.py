"""Two local learned layers. Hold precision, partition, input and output contract fixed."""
from advance import *

def inputs(h,b,c,u,k,seed):
    rng=np.random.default_rng(seed)
    def init(shape):return t.from_numpy(rng.integers(-3,4,size=shape).astype('f'))/4
    return init((2*h,b,c)),init((c,u)),init((u,k))

def layer(y,w):
    return t.relu(y@w)

def solution(x,u,v):
    # Independent full-domain fluxes, no replicated interface.
    z=layer(t.from_numpy(edges(x.numpy())),u)
    return z,t.from_numpy(edges(z.numpy()))@v

def kernel(x,u,v,r,k,kind):
    def ask(a):
        return Flight(sendpart(a,r,k),k,r,kind,pack=False).wait()
    z=layer(apply(x,ask(x),r),u)
    if k==2:
        owned=z[1:]if r else z[:-1]
        remote=sendpart(z,r,1)
    else:
        owned=z
        remote=ask(z)
    return owned,apply(owned,remote,r)@v

def run(i,n,dev,p,seed,sync):
    cases={}
    for h,b,c,u,k in ((32,64,128,16,32),(32,64,128,512,32),(64,128,128,512,32),(4,512,2048,16,32)):
        values=inputs(h,b,c,u,k,seed)
        ref=[a.chunk(2)[i]for a in solution(*values)]
        a,w,v=values
        x=a.chunk(2)[i].to(dev)
        u0=w.to(dev);v0=v.to(dev)
        jobs={kind+str(depth):(lambda depth=depth,kind=kind:kernel(x,u0,v0,i,depth,kind))
              for kind in ('pair','all')for depth in [1,2]}
        ts=clocks(jobs,sync,seed+u+h,21 if dev!='cpu' else 7,4)
        checks={name:[equal(out,gold)for out,gold in zip(f(),ref)]for name,f in jobs.items()}
        cases[f'{h}x{b}x{c}x{u}']=dict(shape=[h,b,c,u,k],input=list(map(stamp,values)),
            times=ts,match=checks,peak=measure(jobs,sync)if dev!='cpu' else {})
    return dict(cases=cases)
if __name__=='__main__':trial(run)
