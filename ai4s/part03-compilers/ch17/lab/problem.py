"""Deterministic feature, graph, coefficient and validation fixtures. FP32 by default."""
from pathlib import Path
from torch.nn.functional import linear
import torch as t
import json,hashlib,os,sys,math,statistics,random,re,time
from rewrite import backend
def save(f,body):
    with Path(f).open('x')as stream:json.dump(body,stream,indent=1,allow_nan=False)
def load(f):return json.loads(Path(f).read_text())
def digest(b):return hashlib.sha256(b).hexdigest()
def summary(x):
    x=x.detach().cpu().contiguous()
    return dict(shape=list(x.shape),dtype=str(x.dtype),sha=digest(x.numpy().tobytes()),
        head=x.flatten()[:5].tolist(),bytes=nbytes(x))
def nbytes(x):return x.numel()*x.element_size()
def unique(xs):
    stores={}
    for x in xs:
        s=x.untyped_storage()
        stores[(str(x.device),s.data_ptr())]=s.nbytes()
    return sum(stores.values())
def endpoints(n,m,mode='even',salt=17):
    if n<=0 or m<0:raise ValueError()
    k=t.arange(m)
    rng=t.Generator().manual_seed(salt)
    src=(k*5+1+k//n)%n
    if mode=='even':dst=k%n
    elif mode=='hot':dst=t.where(k%8==0,k%n,0)
    elif mode=='vacant':
        src=src%(n//2);dst=k%(n//2)
    elif mode=='random':return t.randint(n,(2,m),generator=rng)
    else:raise ValueError(mode)
    return t.stack((src,dst))[:,t.randperm(m,generator=rng)]
def validate(ix,n,m):
    if ix.device.type!='cpu' or ix.shape!=(2,m)or ix.dtype!=t.long:raise ValueError('endpoints')
    if m and (ix.min()<0 or ix.max()>=n):raise ValueError('outside table')
def features(n,m,f=16,mode='even',h=None,a=None,idx=None):
    ix=endpoints(n,m,mode)if idx is None else idx
    validate(ix,n,m)
    a=a or f;h=h or f
    rng=t.Generator().manual_seed(7100+n+m)
    def r(*s):return t.randn(*s,generator=rng)*.125
    return r(m,a),r(n,f),ix,r(h,a+2*f),r(h)
def direct(e,x,ix,w,b):
    s,d=ix[0],ix[1]
    z=t.cat((e,x[s],x[d]),1)
    return linear(z,w,b)
def project(e,x,ix,w,b):
    we,ws,wd=w.split((e.shape[1],x.shape[1],x.shape[1]),1)
    return linear(e,we)+linear(x,ws)[ix[0]]+linear(x,wd,b)[ix[1]]
def ref(args):
    e,x,ix,w,b=args
    return direct(e.double(),x.double(),ix,w.double(),b.double())
def trainable(xs,device='cpu',train=True):
    return tuple(v.detach().clone().to(device).requires_grad_(train and v.is_floating_point())for v in xs)
def step(fn,args,upstream):
    y=fn(*args)
    if upstream is None:return (y,)
    return y,*t.autograd.grad(y,[a for a in args if a.requires_grad],upstream)
def compare(a,b,rtol=3e-4,atol=1e-5):
    assert len(a)==len(b)
    out=[]
    for x,y in zip(a,b):
        x=x.detach().cpu();y=y.detach().cpu()
        assert x.shape==y.shape and t.isfinite(x).all()and t.isfinite(y).all()
        t.testing.assert_close(x.double(),y.double(),rtol=rtol,atol=atol)
        out.append(float((x.double()-y.double()).abs().max())if x.numel() else 0.)
    return out
def fixture():
    e=t.tensor([[-2.],[4.],[1.],[3.]])
    x=t.tensor([[2.],[1.],[-1.],[5.]])
    ix=t.tensor([[0,0,2,1],[1,2,1,2]])
    w=t.tensor([[1.,2.,-3.]])
    return e,x,ix,w,t.tensor([.5])
def toy():
    xs=fixture();up=t.tensor([[1.],[2.],[-1.],[3.]])
    a=step(direct,trainable(xs),up);q=step(project,trainable(xs),up)
    assert compare(a,q)==[0.]*5
    e,x,i,w,b=xs
    return dict(inputs=[v.tolist()for v in xs],up=up.tolist(),results=[v.tolist()for v in a],
           wrong_bias=(q[0]+2*b).tolist(),swapped=direct(e,x,i.flip(0),w,b).tolist(),
           relu=[max(0,sum([-2,4,-3])),sum(max(0,k)for k in (-2,4,-3))])
