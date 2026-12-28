"""bki,ir,ro -> bko. The two factors here are shared across k."""
from clocks import *
import opt_einsum as oe
import torch.backends.opt_einsum as planner
expr='bki,ir,ro->bko'
principal=(8,128,16,64,16)
small=(2,2,16,64,16)
thin=(8,128,64,8,64)
tie=(8,20,64,40,64)
def make(dims=principal,layout='inter',dtype=t.float32,frame=0,revision=0):
    b,k,i,r,o=dims
    def draw(shape,seed):
        rnd=t.Generator().manual_seed(seed)
        def part():
            return t.randint(-8,9,shape,generator=rnd).to(t.float64)/32
        z=part()
        return (t.complex(z,part()) if dtype.is_complex else z).to(dtype)
    x=draw((b,k,i),230+frame)
    if layout=='inter':x=x.transpose(1,2).contiguous().transpose(1,2)
    elif layout!='row':raise ValueError(layout)
    return x,draw((i,r),457+revision),draw((r,o),599+revision)
def dims_of(q):
    x,a,w=q
    assert x.size(-1)==a.size(0) and a.size(1)==w.size(0)
    return (*x.shape,a.size(1),w.size(1))
def move(q,dev):return tuple(v.to(dev)for v in q)
def leaves(q):return tuple(v.detach().requires_grad_()for v in q)
def params(q):return [dict(**stamp(v),data=info(v)) for v in q]
def all_at_once(x,a,w):return t.einsum(expr,x,a,w)
def left(x,a,w):return (x@a)@w
def right(x,a,w):return x@(a@w)
def split_left(x,a,w):return t.einsum('bkr,ro->bko',t.einsum('bki,ir->bkr',x,a),w)
def split_right(x,a,w):return t.einsum('bki,io->bko',x,t.einsum('ir,ro->io',a,w))
def flat_left(x,a,w):
    z=x.reshape(-1,x.shape[2])
    return ((z@a)@w).reshape(x.size(0),x.size(1),w.size(1))
def flat_right(x,a,w):
    z=x.reshape(-1,x.shape[2])
    return (z@(a@w)).reshape(x.size(0),x.size(1),w.size(1))
def batch_left(x,a,w):
    z=t.bmm(x,a.unsqueeze(0).expand(x.size(0),-1,-1))
    return t.bmm(z,w.unsqueeze(0).expand(x.size(0),-1,-1))
def batch_right(x,a,w):
    return t.bmm(x,(a@w).unsqueeze(0).expand(x.size(0),-1,-1))
def collapse_left(x,a,w):
    z=x.reshape(1,-1,x.size(2))
    y=t.bmm(t.bmm(z,a.unsqueeze(0)),w.unsqueeze(0))
    return y.reshape(x.size(0),x.size(1),w.size(1))
def kept(x,u):
    return (x.reshape(-1,x.shape[-1])@u).view(x.size(0),x.size(1),u.size(1))
routes={'auto':all_at_once,'left':left,'right':right,'flatL':flat_left,'flatR':flat_right,
        'splitL':split_left,'splitR':split_right,'batchL':batch_left,'batchR':batch_right,'oneL':collapse_left}
def loss(y):
    if y.is_complex():return t.view_as_real(y).square().sum()/2
    return y.square().sum()/2
def train(fn,q):
    p=leaves(q);y=fn(*p)
    return (y,*t.autograd.grad(loss(y),p))
def reference(q):
    """Independent analytic pullback in FP64 or complex128 on the CPU."""
    dtype=t.complex128 if q[0].is_complex() else t.float64
    x,a,w=(u.detach().cpu().to(dtype)for u in q)
    z=x.view(x.size(0),x.size(1),-1).contiguous().view(-1,x.size(2))
    h=z@a;y=h@w;g=y@w.mH
    return y.view(x.size(0),x.size(1),w.size(1)),(g@a.mH).view(x.shape),z.mH@g,h.mH@y
def errors(result,ref,tol=2e-4):
    return [diff(v,w,tol,tol)for v,w in zip(result,ref,strict=True)]
def plan(shape):
    b,k,i,r,o=shape;n=b*k
    return {'L':[n*r*(i+o),n*r],'R':[i*o*(n+r),i*o]}
def repair(grad,x,w,mask):
    # Only the verified real 3D x 2D shared-weight specialization.
    if x.ndim!=3 or w.ndim!=2 or not all(mask) or x.is_complex() or w.is_complex():
        raise NotImplementedError('requires real 3D @ 2D and both gradients')
    gx=t.matmul(grad,w.transpose(0,1))
    per=t.matmul(x.transpose(1,2),grad)
    return gx,per.sum(dim=0)
def reduce_flat(grad,x,w,mask):
    if x.ndim!=3 or w.ndim!=2 or not all(mask) or x.is_complex() or w.is_complex():
        raise NotImplementedError('requires real 3D @ 2D and both gradients')
    z=x.reshape(-1,x.size(2));h=grad.reshape(-1,grad.size(2))
    return (h@w.t()).reshape(x.shape),z.t()@h
