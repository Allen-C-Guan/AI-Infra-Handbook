"""A compressed array of eleven rows. Log logical HDF5 selections and chunk coordinates."""
from world import *
import numpy as np,h5py
def labels(k):return 1/8 if k<2 else -1/16
def build(filename,n,seed):
    rng=np.random.default_rng(seed)
    data=(2*rng.integers(0,2,(7,n),dtype=np.int16)-1).astype('f4')
    y=np.stack([data[k:k+4].prod(0)*labels(k) for k in range(4)])
    with h5py.File(filename,'x')as f:
        d=f.create_dataset('series',data=np.concatenate((data,y)),chunks=(2,n),compression='gzip',compression_opts=1)
        f.flush()
        sizes=[int(d.id.get_chunk_info_by_coord((r,0)).size)for r in range(0,11,2)]
    return sizes
def fetch(f,keys,route,log=None):
    def take(a,b):
        if log is not None:
            log.append(dict(span=[a,b],chunks=list(range(a//2,(b-1)//2+1)),bytes=(b-a)*f.shape[1]*4))
        return f[a:b]
    if route=='batch':
        # Only adjacent starts are allowed. A different plan needs a different coalescer.
        lo=min(keys)
        if len(keys)!=2 or set(keys)!={lo,lo+1}:raise ValueError('unsupported grouping')
        big=take(lo,lo+9)
        y=[big[i-lo+7]for i in keys]
        x=[big[i-lo:i-lo+4]for i in keys]
    elif route=='direct':
        x=[take(i,i+4) for i in keys]
        y=[take(i+7,i+8)[0]for i in keys]
    else:raise KeyError(route)
    mask=np.stack([np.arange(f.shape[1])%4<(1 if k<2 else 3)for k in keys])
    return tuple(t.from_numpy(v)for v in (np.stack(x),np.stack(y),mask))
def verify(raw,keys):
    x,y,m=raw
    for i,k in enumerate(keys):
        assert t.equal(x[i].prod(0)*labels(k),y[i])
        assert int(m[i].sum())==x.size(-1)*(1 if k<2 else 3)//4
    return dict(keys=keys,count=int(m.sum()),data=[stamp(a)for a in raw])
