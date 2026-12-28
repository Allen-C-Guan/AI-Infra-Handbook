"""Versioned fixture and acceptance boundary shared with chapter 26. All indexing is zero based."""
import numpy as np
import torch as t
import hashlib,itertools
VERSION='recv37.v1'
E,N,F=140,8,37
PATTERNS={'even':(17,17,17,17,18,18,18,18),
          'skew':(0,1,2,5,32,97,1,2),
          'hot':(0,0,0,0,0,140,0,0)}
def validate(ptr,m=E):
    if not isinstance(ptr,(tuple,list)) or len(ptr)!=N+1:raise ValueError('need 9 row boundaries')
    if type(m)!=int or m<0:raise ValueError('edge count')
    if any(type(v)!=int for v in ptr):raise ValueError('integer positions required')
    if ptr[0]!=0 or ptr[-1]!=m:raise ValueError('wrong first or last position')
    if any(a>b for a,b in zip(ptr,ptr[1:])):raise ValueError('negative row length')
    return tuple(ptr)
def boundaries(name):
    return validate([0,*itertools.accumulate(PATTERNS[name])])
def call_check(x,ptr):
    if x.ndim!=2 or x.shape[1]!=F or len(x)!=E:raise ValueError('one [140,37] input required')
    validate(ptr,len(x))
    if x.dtype!=t.float32 or not x.is_contiguous():raise ValueError('contiguous FP32 required')
def make(name,copies=1,variant=0,shuffled=False):
    if type(copies)!=int or copies<1 or copies>4096:raise ValueError('outside fixture')
    base=np.repeat(np.arange(N,dtype='int64'),PATTERNS[name])
    dst=(base+N*np.arange(copies,dtype='int64')[:,None]).reshape(-1)
    g=np.random.default_rng(2000+variant)
    x=g.integers(-16,17,size=(copies*E,F),dtype='int16').astype('float32')/8
    dy=g.integers(-8,9,size=(copies*N,F),dtype='int16').astype('float32')/4
    if shuffled:
        p=np.random.default_rng(2064).permutation(len(x))
        x=x[p];dst=dst[p]
    return tuple(t.from_numpy(u) for u in (x,dst,dy))
def reference(data):
    """Independent double-precision accumulation, no segment or torch scatter."""
    x,dst,dy=[u.detach().cpu().numpy() for u in data]
    if x.shape!=(len(dst),F) or dy.shape[1]!=F or dst.dtype!=np.int64:raise ValueError('data')
    if dst.min()<0 or dst.max()>=len(dy):raise ValueError('index')
    y=np.zeros(dy.shape,dtype=np.float64)
    np.add.at(y,dst,x)
    return t.from_numpy(y.astype('float32')),t.from_numpy(dy[dst].copy())
def digest(x):
    a=x.detach().cpu().contiguous().numpy()
    return dict(shape=list(a.shape),dtype=str(a.dtype),sha=hashlib.sha256(a.tobytes()).hexdigest(),bytes=a.nbytes)
def guard(count,value=-4093.,device='cpu'):
    whole=t.full((count+64,),value,dtype=t.float32,device=device)
    return whole,whole[32:-32].view(-1,F)
def accept(whole,want,value=-4093.):
    z=whole.detach().cpu()
    if not (z[:32].eq(value).all() and z[-32:].eq(value).all()):raise AssertionError('guard changed')
    if z.dtype!=want.dtype or not t.equal(z[32:-32].view(-1,F),want.detach().cpu()):raise AssertionError('result')
def manifest():
    meta=dict(version=VERSION,cases={})
    for name in PATTERNS:
        q=make(name);y,dx=reference(q)
        meta['cases'][name]=dict(ptr=boundaries(name),inputs=[digest(v)for v in q],outputs=[digest(y),digest(dx)],
            first=y[:,0].tolist(),last=y[:,-1].tolist())
    return meta
