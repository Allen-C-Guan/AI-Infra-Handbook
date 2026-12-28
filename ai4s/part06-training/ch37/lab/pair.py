"""Synthetic square tensor. Two local matrix stages exchange the independent axis."""
from world import *
def make(m,n,seed):
    assert n>=m and n%2==0
    g=t.Generator().manual_seed(seed+m)
    x=t.zeros(n,n,8)
    x[:m,:m]=t.randint(-3,4,(m,m,8),generator=g)/8
    b=t.zeros(n,n)
    b[:m,:m]=t.randint(-3,4,(m,m),generator=g)/32+.01
    ids=t.arange(n)<m
    mask=(ids[:,None]&ids[None,:]).float().unsqueeze(-1)
    return x,b,mask
def local(x,b,mask,m):
    q=t.bmm(x,x.transpose(1,2))/4+b
    r=t.relu(q)*mask
    return (x+t.bmm(r,x)/m)*mask
def oracle(m,seed):
    x,b,mask=make(m,m,seed)
    x=x.double().requires_grad_();b=b.double().requires_grad_()
    z=local(x,b,mask.double(),m)
    y=local(z.transpose(0,1),b,mask.double(),m)
    loss=y.square().sum()/(2*m*m*8)
    dx,db=t.autograd.grad(loss,(x,b))
    return y.detach(),dx,db,b.detach()-db/8
def prepare(i,p,raw,dev):
    x,b,mask=raw
    return x.chunk(p)[i].to(dev).contiguous(),b.to(dev),mask.chunk(p)[i].to(dev).contiguous()
def check(values,ref,i,p,m,n):
    span=n//p
    errs=[];peak=[]
    for j,(a,target) in enumerate(zip(values,ref,strict=True)):
        b=t.zeros(((n,n,8)if j<2 else (n,n)),dtype=t.float64)
        b[:m,:m]=target
        if j<2:b=b[i*span:(i+1)*span]
        q=a.detach().cpu().double()
        t.testing.assert_close(q,b,rtol=1e-4,atol=2e-8)
        errs.append((q-b).abs().max().item())
        peak.append(stamp(a))
    return dict(errors=errs,checked=peak)
def work(m,n,p):
    return dict(axis=n//p,state=n*n*8*4//p,one_score=(n**3//p)*4,shared=n*n*4,
        bmm_flops=8*n**3*8//p,useful_flops=8*m**3*8,send=(n*n*8*4//p)*(p-1)//p)
def step(args,m,n,send=lambda x:x.transpose(0,1).contiguous(),merge=None,denom=None):
    a,h,mask=args
    x=a.detach().requires_grad_();b=h.detach().requires_grad_()
    z=local(x,b,mask,m)
    y=local(send(z),b,mask,m)
    size=m if denom is None else denom
    loss=y.square().sum()/(2*size*size*8)
    dx,db=t.autograd.grad(loss,(x,b))
    if merge:merge(db)
    return y.detach(),dx,db,b.detach()-db/8
def shapes():
    return [(n,n)for n in (16,32,64,128)]+[(48,48),(48,64)]
