"""All policies use the same network, scalar loss, and one plain SGD step per request."""
import contextlib,copy,math,functools
import torch as t
from torch.utils.checkpoint import checkpoint,create_selective_checkpoint_contexts
from baseline7 import inputs,T

LR=.01

def example(n=160):
    m,z=inputs()
    if n>len(z):
        gen=t.Generator().manual_seed(1802)
        z=t.cat([z,t.rand(n-len(z),2,generator=gen,dtype=t.float64)])
    return m,z[:n].clone()

def flat(m,grad=False):
    return t.cat([(p.grad if grad else p.detach()).flatten()for p in m.parameters()])

def residual(m,p,order=2,stop=False,*,track=True):
    u=m(p)
    if order==0:return u
    gx,gs=t.autograd.grad(u.sum(),p,create_graph=track or order==2)[0].unbind(1)
    if order==1:return gs
    gxx=t.autograd.grad(gx.sum(),p,create_graph=track)[0][:,0]
    return gs-T*(gxx.detach() if stop else gxx)

def projected(m,p,order=2):
    # The model is independent across points. All x columns can be seeded together.
    one=t.ones_like(p[:,0]);zero=t.zeros_like(one)
    ex=t.stack([one,zero],1);es=t.stack([zero,one],1)
    if order==0:return m(p)
    gs=t.func.jvp(m,(p,),(es,))[1]
    if order==1:return gs
    def slope(q):return t.func.jvp(m,(q,),(ex,))[1]
    gxx=t.func.jvp(slope,(p,),(ex,))[1]
    return gs-T*gxx

def piece(m,raw,order,kind,total,fn=None):
    p=raw.detach().clone().requires_grad_(True)
    if fn is not None:r=fn(p)
    elif kind=='model':
        r=residual(lambda q:checkpoint(m,q,use_reentrant=False),p,order)
    elif kind=='select':
        context=functools.partial(create_selective_checkpoint_contexts,[t.ops.aten.addmm.default])
        r=residual(lambda q:checkpoint(m,q,use_reentrant=False,context_fn=context),p,order)
    elif kind in ('region','no_rng','checkpoint_blocks'):
        r=checkpoint(lambda q:residual(m,q,order),p,use_reentrant=False,preserve_rng_state=kind!='no_rng')
    elif kind=='reentrant':
        r=residual(lambda q:checkpoint(m,q,use_reentrant=True),p,order)
    elif kind=='jvp':r=projected(m,p,order)
    else:r=residual(m,p,order,stop=kind=='cut')
    return r.square().sum()/total

def reencode(m,raw,order):
    # Evaluate the scalar and its outer sensitivity, then reconstruct the field for each term.
    if order!=2:raise ValueError('split form is defined for order 2')
    n=len(raw)
    q=raw.detach().clone().requires_grad_()
    r=residual(m,q,2,track=False).detach()
    seed=r*(2/n)
    loss=r.square().sum()/n
    p=raw.detach().clone().requires_grad_()
    slope=residual(m,p,1)
    slope.backward(seed)
    del p,slope
    p=raw.detach().clone().requires_grad_()
    gx=t.autograd.grad(m(p).sum(),p,create_graph=True)[0][:,0]
    gxx=t.autograd.grad(gx.sum(),p,create_graph=True)[0][:,0]
    gxx.backward(-T*seed)
    return loss

def objective(m,z,kind='full',width=37,order=2,fn=None):
    if kind=='reencode':return reencode(m,z,order)
    if kind not in ('full','cut','immediate','deferred','wrong','model','region',
                    'select','reentrant','jvp','graph','field','checkpoint_blocks','no_rng'):raise ValueError(kind)
    if order not in (0,1,2):raise ValueError(order)
    pieces=z.split(width)if kind in ('immediate','deferred','wrong','checkpoint_blocks')else (z,)
    live=[];total=None
    for chunk in pieces:
        den=len(chunk)*len(pieces) if kind=='wrong' else len(z)
        loss=piece(m,chunk,order,kind,den,fn)
        total=loss.detach() if total is None else total+loss.detach()
        if kind in ('deferred','checkpoint_blocks'):live.append(loss)
        else:loss.backward()
        del loss
    if live:sum(live).backward()
    return total

def update(m,z,kind='full',width=37,order=2,fn=None):
    m.zero_grad(set_to_none=True)
    loss=objective(m,z,kind,width,order,fn)
    with t.no_grad():
        for p in m.parameters():p.add_(p.grad,alpha=-LR)
    return loss

def result(m,loss):return loss.detach().clone(),flat(m,True).clone(),flat(m).clone()
def run(z,m,*args):
    new=copy.deepcopy(m)
    return result(new,update(new,z,*args))

def compare(got,want,tol=1e-10):
    diffs=[(a-b).abs().max().item()for a,b in zip(got,want)]
    rel=float((got[1]-want[1]).norm()/want[1].norm().clamp_min(1e-30))
    return dict(loss=float(got[0]),max_error=diffs,relative=rel,accepted=all(
        t.allclose(x,y,rtol=tol,atol=tol) and t.isfinite(x).all().item()for x,y in zip(got,want)))
