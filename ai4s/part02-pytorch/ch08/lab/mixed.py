"""A forward-only intermediate breaks a mixed derivative despite correct first gradients."""
import sys,json
from pathlib import Path
import torch as t

class Lost(t.autograd.Function):
    @staticmethod
    def forward(ctx,x,a):
        tmp=x*a
        ctx.save_for_backward(x,tmp)
        return tmp*x
    @staticmethod
    def backward(ctx,g):
        x,tmp=ctx.saved_tensors
        return g*2*tmp,g*x.square()
class Rebuilt(t.autograd.Function):
    @staticmethod
    def forward(ctx,x,a):
        ctx.save_for_backward(x,a)
        return a*x*x
    @staticmethod
    def backward(ctx,g):
        x,a=ctx.saved_tensors
        return g*2*(x*a),g*x.square()

def check(kind):
    def result(x,a):
        main=a*x*x if kind is None else kind.apply(x,a)
        return main+a*x
    x=t.tensor(2.,requires_grad=True);a=t.tensor(3.,requires_grad=True)
    y=result(x,a)
    dx,da=t.autograd.grad(y,(x,a),create_graph=True)
    loss=dx.square()/2
    d=t.autograd.grad(loss,a)[0]
    # Independent finite difference of a scalar objective constructed from the analytic slope.
    ref=lambda z: .5*(z*(2*2+1))**2
    h=1e-5;fd=(ref(3+h)-ref(3-h))/(2*h)
    opts=dict(eps=1e-6,rtol=1e-4,atol=1e-6,raise_exception=False)
    first=t.autograd.gradcheck(result,(x,a),**opts)
    second=t.autograd.gradgradcheck(result,(x,a),grad_outputs=t.tensor(1.,requires_grad=True),**opts)
    assert first and (second==(kind is not Lost))
    assert (y.item(),dx.item(),da.item())==(18.,15.,6.)
    return dict(value=y.item(),dx=dx.item(),da=da.item(),loss=loss.item(),mixed=d.item(),finite=fd,
        gradcheck=first,gradgradcheck=second,updated=(a-.01*d).item())
if __name__=='__main__':
    t.set_default_dtype(t.float64);t.manual_seed(11)
    data={name:check(k)for name,k in [('eager',None),('lost',Lost),('rebuilt',Rebuilt)]}
    with Path(sys.argv[1]).open('x')as f:json.dump(data,f,indent=1)
    print(data)
