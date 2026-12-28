"""CPU training interface, a standard composition and intentionally faulty alternatives."""
import torch as t
from torch import Tensor
from oracle import validate

def metadata(x,ptr):
    if x.layout!=t.strided or ptr.layout!=t.strided:raise ValueError('strided')
    if x.ndim!=2 or ptr.ndim!=1:raise ValueError('rank')
    if x.dtype not in (t.float32,t.float64) or ptr.dtype!=t.long:raise ValueError('dtype')
    if x.device!=ptr.device or x.device.type!='cpu':raise ValueError('device')
    t._check(x.size(1)>0)
    t._check(ptr.numel()>=1)
def checked(x,ptr):
    metadata(x,ptr)
    validate(ptr.tolist(),x.size(0))
def fake(x,ptr):
    metadata(x,ptr)
    return x.new_empty((ptr.size(0)-1,x.size(1)))
def owners(ptr,n):
    return t.repeat_interleave(ptr[1:]-ptr[:-1],output_size=n)
def from_ids(x,ids,rows):
    return x.new_zeros((rows,x.size(1))).index_add(0,ids,x)
def composite(x,ptr):
    return from_ids(x,owners(ptr,x.size(0)),ptr.size(0)-1)
def native(x,ptr):
    if x.size(0)==0:
        return x.new_zeros((ptr.size(0)-1,x.size(1)))+x.sum()*0.
    return t.segment_reduce(x,'sum',offsets=ptr)
def real(x,ptr):
    checked(x,ptr)
    return native(x,ptr)
def setup(ctx,inputs,output):
    x,ptr=inputs
    ctx.save_for_backward(ptr)
    ctx.count=x.size(0)
def backward(ctx,grad):
    ptr,=ctx.saved_tensors
    return grad.index_select(0,owners(ptr,ctx.count)),None
def twice(ctx,grad):
    dx,_=backward(ctx,grad)
    return dx*2,None
def stop(ctx,grad):
    dx,_=backward(ctx,grad)
    return dx.detach(),None
def register(label,vjp):
    @t.library.custom_op('rowbook::'+label,mutates_args=(),device_types='cpu')
    def value(x:Tensor,ptr:Tensor)->Tensor:
        return real(x,ptr)
    value.register_fake(fake)
    value.register_autograd(vjp,setup_context=setup)
    return value
correct=register('reduce',backward)
double=register('double',twice)
cut=register('cut',stop)
