"""First-order CPU teaching prototype for canonical unique CSR entries.
The original-edge->coalesced-value mapping remains ordinary differentiable PyTorch.
"""
from pathlib import Path
import torch as t,json,sys
from torch.autograd.function import once_differentiable
from edges import join,inputs,prepare,check
class RowProduct(t.autograd.Function):
    @staticmethod
    def forward(ctx,x,values,ptr,col):
        # Entry invariant: rows are canonical, strictly increasing within each row.
        if x.device.type!='cpu' or x.dtype not in (t.float32,t.float64) or x.ndim!=2:
            raise ValueError('rank-2 CPU FP32/64 only')
        a=t.sparse_csr_tensor(ptr,col,values,size=(len(ptr)-1,len(x)),check_invariants=True)
        ctx.save_for_backward(a,x)
        return t.sparse.mm(a,x)
    @staticmethod
    @once_differentiable
    def backward(ctx,g):
        a,x=ctx.saved_tensors
        dx=da=None
        if ctx.needs_input_grad[0]:dx=t.sparse.mm(a.transpose(0,1),g)
        if ctx.needs_input_grad[1]:
            # Return just the entries on the forward pattern. beta=0 drops prior values.
            da=t.sparse.sampled_addmm(a,g,x.t(),beta=0).values()
        return dx,da,None,None

def aggregated(x,w,plan):
    return RowProduct.apply(x,plan.values(w),plan.ptr,plan.col)
def main(out):
    t.set_num_threads(1);logs={}
    for name in ('A','B','AB','BA'):
        x,i,j,w,g=inputs(join(name));plan=prepare(i,j,len(x),len(g))
        x.requires_grad_();w.requires_grad_()
        y=aggregated(x,w,plan)
        dx,dw=t.autograd.grad(y,(x,w),g)
        truth=check(join(name),y,dx,dw)
        def fn(v,a):return aggregated(v,a,plan)
        assert t.autograd.gradcheck(fn,(x,w),eps=1e-6,atol=1e-5,rtol=1e-5)
        logs[name]=dict(result=truth,gradcheck=True)
    x,i,j,w,g=inputs(join('B'))
    # Two identical coordinates supplied as separate columns must be canonicalized first.
    try:RowProduct.apply(x,w,t.tensor([0,2,2,4,6,6]),t.tensor([1,1,0,2,1,2]))
    except RuntimeError as e:logs['rejection']=str(e).splitlines()[0]
    else:raise AssertionError('noncanonical CSR accepted')
    plan=prepare(i,j,len(x),len(g));x.requires_grad_();w.requires_grad_()
    y=aggregated(x,w,plan)
    dx=t.autograd.grad(y,x,g,create_graph=True)[0]
    assert not dx.requires_grad
    logs['coordinate_grad_connected']=dx.requires_grad
    with out.open('x')as f:json.dump(logs,f,indent=1)
    print(logs['B'],logs['rejection'])
if __name__=='__main__':main(Path(sys.argv[1]))
