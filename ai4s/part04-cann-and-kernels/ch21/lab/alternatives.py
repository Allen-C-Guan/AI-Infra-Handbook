"""Narrow, first-order CPU prototypes. Require canonical sorted, unique CSR from packing.plan."""
from packing import *
from torch.autograd.function import once_differentiable

def exact_slots(grad,ptr,col):
    # A matching number of entries alone is insufficient.
    if (grad.layout!=t.sparse_csr or tuple(grad.shape)!=(len(ptr)-1,)*2
        or not t.equal(grad.crow_indices(),ptr)or not t.equal(grad.col_indices(),col)):
        raise ValueError('gradient pattern changed')
    return grad.values()

class CheckedCSR(t.autograd.Function):
    @staticmethod
    def forward(ctx,ptr,col,a):
        if a.device.type!='cpu':raise ValueError('CPU only')
        ctx.save_for_backward(ptr,col)
        ctx.set_materialize_grads(False)
        return t.sparse_csr_tensor(ptr,col,a,(len(ptr)-1,)*2,check_invariants=True)
    @staticmethod
    @once_differentiable
    def backward(ctx,grad):
        ptr,col=ctx.saved_tensors
        if grad is None:return None,None,None
        return None,None,exact_slots(grad,ptr,col)

def checked(x,w,z):
    a=values(w,z)
    A=CheckedCSR.apply(z.ptr,z.col,a)
    return augmented(x,lambda u:t.sparse.mm(A,u))

class Stencil(t.autograd.Function):
    @staticmethod
    def forward(ctx,x,a,z,rev):
        if x.device.type!='cpu':raise ValueError('CPU only')
        ctx.save_for_backward(x,a,z.ptr,z.col,z.row,*rev)
        return augmented(x,lambda v:t.sparse.mm(matrix(z,a),v))
    @staticmethod
    @once_differentiable
    def backward(ctx,h):
        x,a,ptr,col,row,tr,tc,perm=ctx.saved_tensors
        n=len(x)
        dx=da=None
        if ctx.needs_input_grad[0]:
            AT=t.sparse_csr_tensor(tr,tc,a[perm],(n,n))
            degree=a.new_zeros(n).index_add_(0,row,a)
            dx=t.sparse.mm(AT,h)-degree[:,None]*h
        if ctx.needs_input_grad[1]:
            mask=t.sparse_csr_tensor(ptr,col,t.ones_like(a),(n,n))
            sample=t.sparse.sampled_addmm(mask,h,x.T,beta=0.)
            da=exact_slots(sample,ptr,col)-(h*x).sum(1)[row]
        return dx,da,None,None

def sampled(x,w,z,rev):
    return Stencil.apply(x,values(w,z),z,rev)
def csr_leaf(q,z):
    # Independent local derivative at the matrix boundary (no original weight graph).
    x=q.x.detach().requires_grad_()
    A=matrix(z,values(q.w.detach(),z),checked=True).detach().requires_grad_()
    y=augmented(x,lambda u:t.sparse.mm(A,u))
    gx,gA=t.autograd.grad(y,(x,A),q.dy)
    da=exact_slots(gA,z.ptr,z.col)
    return y,gx,da,gA.layout
