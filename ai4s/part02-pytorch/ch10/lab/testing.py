"""Independent derivatives of the forward vs derivatives of the supplied backward."""
from pathlib import Path
import sys,json
import torch as t
import rows
from oracle import small,ref,pull

def sample():
    q=small()
    x,p,g,v=[t.tensor(q[k],dtype=t.long if k=='ptr'else t.double)
             for k in ('x','ptr','upstream','direction')]
    return x.requires_grad_(),p,g,v

def status(fn):
    try:return bool(fn())
    except Exception as e:return type(e).__name__+': '+str(e).splitlines()[0][:200]

def checks(fn,registered):
    x,p,g,v=sample()
    opts=dict(eps=1e-6,atol=1e-5,rtol=1e-4,raise_exception=False,fast_mode=False)
    ans={}
    if registered:
        raw=t.library.opcheck(fn,(x,p),raise_exception=False)
        ans['opcheck']={k:str(v).splitlines()[0][:220]for k,v in raw.items()}
    ans['first']=status(lambda:t.autograd.gradcheck(lambda z:fn(z,p),(x,),**opts))
    ans['second']=status(lambda:t.autograd.gradgradcheck(lambda z:fn(z,p),(x,),
        grad_outputs=(g.clone().requires_grad_(),),**opts))
    return ans

def exercise(fn):
    x,p,g,v=sample()
    y=fn(x,p)
    gx,=t.autograd.grad(y,x,g)
    objective=lambda q:fn(q,p).square().sum()/2
    h=2.**-10
    def first(q):
        q=q.detach().requires_grad_()
        return t.autograd.grad(objective(q),q)[0]
    def forward_only(q):return (fn(q,p)*g).sum()
    with t.no_grad():
        delta=t.zeros_like(x);delta[1,0]=1
        item=(forward_only(x+h*delta)-forward_only(x-h*delta))/(2*h)
        second=(objective(x+h*v)-2*objective(x)+objective(x-h*v))/(h*h)
    along=(first(x+h*v)-first(x-h*v))/(2*h)
    loss=objective(x)
    dx,=t.autograd.grad(loss,x,create_graph=True)
    try:
        hv,=t.autograd.grad(dx,x,v)
        hvp=hv.tolist();score=float((hv*v).sum())
    except RuntimeError as exc:
        hvp=str(exc).splitlines()[0];score=None
    a=t.tensor(1.,requires_grad=True,dtype=t.double)
    theta,=t.autograd.grad(objective(x.detach()*a),a)
    return dict(y=y.tolist(),response=gx.tolist(),linear=float(forward_only(x).detach()),
        value=float(loss.detach()),pred=dx.tolist(),param=theta.item(),step=(a-theta/100).item(),
        first_fd=float(item),second_fd=float(second),jac_of_grad_fd=along.tolist(),hvp=hvp,hessian=score,
        node=type(y.grad_fn).__name__)

def mesh(fn):
    # Chapter 9 B. Original input order, before receiver sorting.
    x=t.tensor([[2,1],[-2,3],[5,4]],dtype=t.double,requires_grad=True)
    w=t.tensor([2,-2,-1,4,0,3],dtype=t.double,requires_grad=True)
    src=t.tensor([1,2,1,0,2,1]);perm=t.tensor([0,2,3,4,5,1])
    g=t.tensor([[2,-1],[9,-8],[-2,5],[1,3],[-3,4]],dtype=t.double)
    z=(x[src]*w[:,None])[perm]
    y=fn(z,t.tensor([0,2,2,4,6,6]))
    dx,dw=t.autograd.grad(y,(x,w),g)
    return dict(y=y.tolist(),dx=dx.tolist(),dw=dw.tolist())

def main(out):
    t.set_num_threads(1);t.manual_seed(1026)
    data={}
    for name,fn in [('direct',rows.native),('combo',rows.composite),('good',rows.correct),
                    ('twice',rows.double),('stop',rows.cut)]:
        d=checks(fn,name not in ('direct','combo'))
        d.update(exercise(fn),mesh=mesh(fn))
        data[name]=d
        print(name,d['first'],d['second'],d.get('opcheck'),d['param'],d['hessian'],flush=True)
    with out.open('x')as f:json.dump(dict(torch=t.__version__,cases=data),f,indent=1)
if __name__=='__main__':main(Path(sys.argv[1]))
