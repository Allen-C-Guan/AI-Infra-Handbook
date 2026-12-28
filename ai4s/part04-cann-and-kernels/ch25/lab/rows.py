"""Shared position offsets across independent sensor grids (G,H,I,J). True means keep."""
from clocks import *
import torch.nn.functional as F

class Example(NamedTuple):
    q:t.Tensor
    k:t.Tensor
    v:t.Tensor
    b:t.Tensor
    keep:t.Tensor
    upstream:t.Tensor
    def on(self,dev,dt):
        return Example(*(r.to(device=dev,dtype=t.bool if r.dtype==t.bool else dt)for r in self))
    def describe(self):
        return {k:info(u) for k,u in self._asdict().items()}

def example(g,h,i,j,d,mode='holes',seed=25,w=None):
    rng=t.Generator().manual_seed(seed)
    def normal(*s):return t.randn(*s,dtype=t.float64,generator=rng)
    q,k=[normal(g,h,n,d)*.55 for n in (i,j)]
    v=normal(g,h,j,w or d)*.7
    b=normal(1,h,i,j)*.8
    up=normal(g,h,i,w or d)*.4
    assert mode in ('prefix','holes','empty','all','late','sharp','none')
    valid=t.ones(g,1,1,j,dtype=t.bool)
    if mode=='prefix':
        valid=t.arange(j)<(j-t.arange(g)%max(1,j//2)).view(g,1,1,1)
    if mode in ('holes','empty','sharp'):
        valid[::2,:,:,1::4]=False
        valid[1::2,:,:,max(1,j//2):]=False
    if mode=='empty':valid[-1]=False
    if mode=='none':valid[:]=False
    if mode=='late':valid[...,:-1]=False
    if mode=='sharp':b=b*1000
    return Example(q,k,v,b,valid,up)

def contract(a):
    q,k,v,b,g,u=a
    n,h,i,d=q.shape;j=k.size(2)
    if min(n,h,i,d,j,v.size(-1))<1:raise ValueError('positive extents')
    if k.shape!=(n,h,j,d)or v.shape[:3]!=(n,h,j):raise ValueError('keys or values')
    if b.shape!=(1,h,i,j)or g.shape!=(n,1,1,j)or g.dtype!=t.bool:raise ValueError('offset or mask')
    if u.shape!=(n,h,i,v.size(-1)):raise ValueError('feedback')
    if any(x.device!=q.device for x in a):raise ValueError('device')
    if q.dtype not in (t.float64,t.float32,t.float16,t.bfloat16)or any(x.dtype!=q.dtype for x in (k,v,b,u)):
        raise ValueError('type')
    if not all(t.isfinite(x).all().item()for x in (q,k,v,b,u)):
        raise ValueError('nonfinite')
    return a

def wide(x):return x if x.dtype in (t.float64,t.float32)else x.float()
def scores(q,k,b):
    return (q@k.transpose(-1,-2))*(q.size(-1)**-.5)+b

def explicit(q,k,v,b,keep):
    s=scores(wide(q),wide(k),wide(b))
    empty=~keep.any(-1,keepdim=True)
    safe=s.masked_fill(~keep,-t.inf).masked_fill(empty,0.)
    prob=safe.softmax(-1).masked_fill(empty,0.)
    return (prob@wide(v)).to(q.dtype)
def combine_bias(b,keep):
    return b.expand(keep.size(0),-1,-1,-1).masked_fill(~keep,-t.inf)
def sdpa(q,k,v,b,keep):
    return F.scaled_dot_product_attention(q,k,v,attn_mask=combine_bias(b,keep),dropout_p=0.)
def scalar_reference(q,k,v,b,keep):
    # CPU-only tiny reference. Skip invalid positions before taking any maximum.
    ans=[]
    for group in range(q.size(0)):
        ids=keep[group,0,0].nonzero().flatten()
        heads=[]
        for h in range(q.size(1)):
            rows=[]
            for i in range(q.size(2)):
                if len(ids):
                    values=[(q[group,h,i]@k[group,h,j])/math.sqrt(q.size(-1))+b[0,h,i,j]for j in ids]
                    a=t.stack(values).softmax(0)
                    r=sum(p*v[group,h,j] for p,j in zip(a,ids))
                else:
                    zero=0*(q[group,h,i].sum()+k[group,h].sum()+b[0,h,i].sum())
                    r=v[group,h,0]*0+zero
                rows.append(r)
            heads.append(t.stack(rows))
        ans.append(t.stack(heads))
    return t.stack(ans)

def run(fn,a,goal='learn'):
    if goal=='forward':return (fn(*a[:5]),)
    count={'train':3,'learn':4}[goal]
    inputs=[x.detach().requires_grad_(i<count)for i,x in enumerate(a[:4])]
    y=fn(*inputs,a.keep)
    return (y.detach(),*t.autograd.grad(y,inputs[:count],a.upstream))
def check(items,refs,tol=1e-5):
    return [diff(x,y,tol,tol)for x,y in zip(items,refs,strict=True)]

def split_rows(q,k,v,b,keep,block):
    # One state per (group,head,query). m of an empty state is 0, its mass is 0.
    if block<=0:raise ValueError('positive tile')
    mass=t.zeros_like(q[...,:1])
    m=t.zeros_like(mass)
    acc=q.new_zeros((*q.shape[:-1],v.size(-1)))
    for j in range(0,k.size(2),block):
        end=j+block
        mask=keep[...,j:end]
        t0=scores(q,k[:,:,j:end],b[...,j:end]).masked_fill(~mask,-t.inf)
        peak=t0.amax(-1,keepdim=True)
        tmp=t.where(mass>0,t.maximum(m,peak),peak)
        new=t.where((mass>0)|mask.any(-1,keepdim=True),tmp,0.)
        alpha=t.where(mass>0,m-new,0.).exp()
        z=(t0-new).exp()
        mass=mass*alpha+z.sum(-1,keepdim=True)
        acc=acc*alpha+z@v[:,:,j:end]
        m=new
    return acc/mass.clamp_min(1.),m,mass

def chunks(q,k,v,b,keep,block):
    return split_rows(*(wide(x)for x in (q,k,v,b)),keep,block)[0].to(q.dtype)
def reverse(q,k,v,b,keep,out,m,mass,up,block,only_bias=False):
    # Recompute from the *final* statistics. Each key tile owns separate K,V and bias columns.
    delta=(up*out).sum(-1,keepdim=True)
    db=[];dk=[];dv=[]
    if not only_bias:dq=t.zeros_like(q)
    den=mass.clamp_min(1.)
    for j in range(0,k.size(2),block):
        sl=slice(j,j+block)
        keys=k[:,:,sl]
        s=scores(q,keys,b[...,sl]).masked_fill(~keep[...,sl],-t.inf)
        p=(s-m).exp()/den
        ds=p*((up@v[:,:,sl].transpose(-1,-2))-delta)
        db.append(ds.sum(0,keepdim=True))
        if not only_bias:
            dot=ds*(q.size(-1)**-.5)
            dq=dq+dot@keys
            dk.append(dot.transpose(-2,-1)@q)
            dv.append(p.transpose(-2,-1)@up)
    bias=t.cat(db,-1)
    if only_bias:return bias
    return dq,t.cat(dk,2),t.cat(dv,2),bias

class RowOp(t.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v,b,keep,block):
        args=tuple(wide(x)for x in (q,k,v,b))
        out,m,mass=split_rows(*args,keep,block)
        ctx.save_for_backward(*args,keep,out,m,mass)
        ctx.block=block;ctx.dtype=q.dtype
        return out.to(q.dtype)
    @staticmethod
    def backward(ctx,up):
        if t.is_grad_enabled():raise RuntimeError('first derivative only')
        grads=reverse(*ctx.saved_tensors,wide(up),ctx.block)
        return (*(a.to(ctx.dtype)for a in grads),None,None)
def stream(block):
    return lambda q,k,v,b,g:RowOp.apply(q,k,v,b,g,block)

def saved(fn,a):
    # Unique storage, not a peak. Include aliases to the input explicitly.
    origin={x.untyped_storage().data_ptr():s for s,x in a._asdict().items()}
    refs={};data=[]
    def record(x):
        addr=x.untyped_storage().data_ptr()
        if addr not in refs:refs[addr]=len(refs)
        data.append(dict(**stamp(x),owner=origin.get(addr),slot=refs[addr]))
        return x
    with t.autograd.graph.saved_tensors_hooks(record,lambda x:x):run(fn,a)
    sizes={r['slot']:r['storage']for r in data if not r['owner']}
    return dict(tensors=data,extra=sum(sizes.values()))
