"""Intentionally reproduce the bool-first diagnostic on the original operator signature."""
import torch as t
from torch import Tensor
import routes

@t.library.custom_op('course13::status_first',mutates_args=(),device_types='cpu')
def status_first(x: Tensor,i: Tensor,p: Tensor) -> tuple[Tensor,Tensor]:
    return routes.custom(x,i,p)
@status_first.register_fake
def fake(x,i,p):
    y,ok=routes.fake(x,i,p)
    return ok,y
def setup(ctx,inputs,output):
    ok,y=output
    routes.setup(ctx,inputs,(y,ok))
def backward(ctx,g_ok,g_y):
    return routes.backward(ctx,g_y,g_ok)
status_first.register_autograd(backward,setup_context=setup)
def comparison(x,i,p):
    ok,y=status_first(x,i,p)
    grad=t.autograd.grad(y,x,t.ones_like(y))[0]
    out=t.library.opcheck(status_first,(x,i,p),raise_exception=False)
    return dict(ok=ok.item(),result=y.tolist(),dx=grad.tolist(),
        checks={k:str(v).splitlines()[0]for k,v in out.items()})
