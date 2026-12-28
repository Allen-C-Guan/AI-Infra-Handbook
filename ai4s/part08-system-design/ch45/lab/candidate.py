"""The workload and independent trajectory reference. Nothing in this module starts a clock."""
import torch as t
import numpy as np
import hashlib

def sha(x):return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()
def workload(seed,width,kind,dev):
    rng=t.Generator().manual_seed(seed*4099+width)
    def draw(shape):return t.randint(-16,17,shape,generator=rng).float()/8
    x=draw((16,width))
    p=draw((8,16,width))
    index=(t.arange(width)-1)%width
    version=tuple(0 if kind=='stable'else i for i in range(8))
    # Do not call the measured torch implementation for the reference.
    a=x.numpy().astype('float64');expected=[]
    for v in version:
        z=p[v].numpy().astype('float64')
        diff=z-np.concatenate([z[:,-1:],z[:,:-1]],1)
        a=.5*a+diff
        expected.append(a.copy())
    ref=t.from_numpy(np.stack(expected)).float()
    return (x.to(dev),p.to(dev),index.to(dev),version),ref,dict(x=sha(x),p=sha(p),answer=sha(ref),versions=version)

def execute(name,args):
    x,p,idx,versions=args
    def build(position):
        if name.endswith('_roll'):return position-position.roll(1,dims=-1)
        return position-position.index_select(-1,idx)
    if name=='loop':
        all_members=[]
        for j in range(len(x)):
            a=x[j]
            track=[]
            for v in versions:
                a=a*.5+build(p[v,j])
                track.append(a)
            all_members.append(t.stack(track))
        return t.stack(all_members,dim=1)
    use=name in ('cache','cache_roll','forced')
    slots={}
    out=[]
    for i,v in enumerate(versions):
        if use:
            k=i if name=='forced'else v
            if k not in slots:slots[k]=build(p[v])
            diff=slots[k]
        else:diff=build(p[v])
        x=.5*x+diff
        out.append(x)
    return t.stack(out)
