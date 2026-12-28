"""Host validation, checked in-graph routes and a CPU-only demonstration custom operator."""
import torch as t
from torch import Tensor
from sample import validate_shape,inspect

def checked(x,i,p):
    validate_shape(x,i,p,p.numel()-1)
    inspect(i.tolist(),p.tolist(),p.numel()-1)

def reduce_rows(x,i,p):
    """Internal only. Requires validated integer destinations and a positive domain."""
    return x.new_zeros((p.shape[0]-1,x.size(1))).index_add(0,i,x)

class Layout:
    """Host owns this snapshot. Revision binds ordered identities, shape and membership."""
    def __init__(self,x,i,p,n,revision,*,vector=False):
        validate_shape(x,i,p,n)
        self.__i=i.detach().clone()
        self.__p=p.detach().clone()
        validate_owned(self.__i,self.__p,n,vector)
        self.__revision=revision
        self.__stamp=(self.__i._version,self.__p._version)
    def inputs(self):
        return self.__i.clone(),self.__p.clone()
    def apply(self,x,revision,executor=reduce_rows):
        if revision!=self.__revision:raise ValueError('stale revision')
        validate_shape(x,self.__i,self.__p,len(self.__p)-1)
        if self.__stamp!=(self.__i._version,self.__p._version):
            raise ValueError('snapshot modified')
        # The trusted synchronous executor is not allowed to edit these inputs.
        return executor(x,self.__i,self.__p)

def valid_slots(i,p,active,count):
    # Shape, rank, dtype, length and p.numel()>=2 have been checked at ingress.
    n=p.numel()-1
    safe=i.clamp(0,n-1)
    edge=t.arange(i.numel(),device=i.device)
    left=p.index_select(0,safe)
    right=p.index_select(0,safe+1)
    belongs=(i>=0)&(i<n)&(edge>=left)&(edge<right)
    ok=(p[0]==0)&(p[-1]==count)&(p[1:]>=p[:-1]).all()
    return ok&((~active)|belongs).all(),safe
def validity(i,p):
    return valid_slots(i,p,t.ones_like(i,dtype=t.bool),i.numel())
def yes(x,i,p):return reduce_rows(x,i,p)
def no(x,i,p):return x.new_zeros((p.numel()-1,x.size(1)))
def conditional(x,i,p):
    ok,safe=validity(i,p)
    return ok,t.cond(ok,yes,no,(x,safe,p))
def select(x,i,p):
    ok,safe=validity(i,p)
    return ok,t.where(ok,yes(x,safe,p),no(x,safe,p))

def pack(x,i,p,n,k):
    validate_shape(x,i,p,n)
    if k<i.numel() or k<1:raise ValueError('bucket capacity')
    # Inactive slots deliberately contain nonzero messages and invalid sentinels.
    extra=k-i.numel()
    values=t.cat((x,x.new_full((extra,x.size(1)),777.)))
    index=t.cat((i,i.new_full((extra,),-1)))
    return values,index,p,i.new_tensor(i.numel())
def bucket(x,i,p,count):
    k=i.numel()
    active=t.arange(k,device=i.device)<count
    ok,safe=valid_slots(i,p,active,count)
    ok=ok&(count>=0)&(count<=k)
    source=t.where((active&ok).unsqueeze(1),x,t.zeros_like(x))
    return ok,reduce_rows(source,safe,p)

@t.library.custom_op('course13::checked_sum',mutates_args=(),device_types='cpu')
def opaque(x: Tensor,i: Tensor,p: Tensor) -> tuple[Tensor,Tensor]:
    validate_shape(x,i,p,p.numel()-1)
    try:inspect(i.tolist(),p.tolist(),p.numel()-1)
    except ValueError:return no(x,i,p),i.new_tensor(False,dtype=t.bool)
    return yes(x,i,p),i.new_tensor(True,dtype=t.bool)
@opaque.register_fake
def fake(x,i,p):
    t._check(p.numel()>=2)
    t._check(x.shape[0]==i.shape[0])
    return x.new_empty((p.size(0)-1,x.size(1))),i.new_empty((),dtype=t.bool)
def setup(ctx,inputs,output):
    x,i,p=inputs
    _,ok=output
    ctx.mark_non_differentiable(ok)
    ctx.save_for_backward(ok,i)
    ctx.n=p.size(0)-1
def backward(ctx,g_y,g_ok):
    ok,i=ctx.saved_tensors
    raw=g_y.index_select(0,i.clamp(0,ctx.n-1))
    return t.where(ok,raw,t.zeros_like(raw)),None,None
opaque.register_autograd(backward,setup_context=setup)
def custom(x,i,p):
    y,ok=opaque(x,i,p)
    return ok,y
def finish(result):
    ok,y=result
    if not bool(ok):raise ValueError('invalid graph')
    return y
def bad_but_safe(x,i,p):
    # Only for illustrating wrong semantics. Clamping is not validation.
    return reduce_rows(x,i.clamp(0,p.size(0)-2),p)
ALTERNATIVES={'cond':conditional,'where':select,'bucket':bucket,'custom':custom}

def validate_owned(i,p,n,vector):
    if not vector:return inspect(i.tolist(),p.tolist(),n)
    import numpy as np
    # Owned, host, int64. Check the original bounds before computing repeats.
    idx=i.numpy()
    table=p.numpy()
    if table[0]!=0 or table[-1]!=idx.size:raise ValueError('endpoints')
    if np.any(table[1:]<table[:-1]):raise ValueError('order')
    if np.any(idx<0) or np.any(idx>=n):raise ValueError('destination')
    expected=np.repeat(np.arange(n,dtype=np.int64),np.diff(table))
    if not np.array_equal(idx,expected):raise ValueError('membership')
