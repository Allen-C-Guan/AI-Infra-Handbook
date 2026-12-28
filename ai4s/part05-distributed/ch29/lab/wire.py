"""One neighbor per worker. Post matching sends and receives and own their storage."""
import torch as t
import torch.distributed as dist
from torch.autograd.function import once_differentiable

class Flight:
    def __init__(self,x,rows,r,kind='pair',pack=True,group=None):
        self.tx=x.contiguous().clone() if pack else x
        assert self.tx.is_contiguous()
        self.rx=x.new_empty((rows,*x.shape[1:]))
        other=1-r
        self.done=False
        assert len(x) and rows
        if kind=='pair':
            ops=[dist.P2POp(dist.isend,self.tx,other,group),
                 dist.P2POp(dist.irecv,self.rx,other,group)]
            self.work=dist.batch_isend_irecv(ops if not r else ops[::-1])
        elif kind=='all':
            src,dst=[0,0],[0,0]
            src[other]=len(x)
            dst[other]=rows
            self.work=[dist.all_to_all_single(self.rx,self.tx,dst,src,group=group,async_op=True)]
        else:raise ValueError(kind)
    def wait(self):
        assert not self.done
        for op in self.work:op.wait()
        self.done=True
        return self.rx

class Borrow(t.autograd.Function):
    """The transpose of the exchange, for first derivatives only."""
    @staticmethod
    def forward(ctx,x,rows,r,kind,history,omit):
        ctx.meta=(len(x),r,kind,history,omit)
        op=Flight(x,rows,r,kind)
        y=op.wait()
        if history is not None:
            # The explicit negative control only. Do not let ctx refer back to its output.
            value=y if getattr(history,'unsafe_demo',False) else y.detach()
            history.append(('read',op.tx.detach(),value,len(op.work)))
        return y
    @staticmethod
    @once_differentiable
    def backward(ctx,grad):
        n,r,kind,history,omit=ctx.meta
        # A logical loss of the contribution. Keep both peers' protocol intact.
        tx=t.zeros_like(grad) if r==omit else grad
        op=Flight(tx,n,r,kind)
        y=op.wait()
        if history is not None:history.append(('return',op.tx.detach(),y.detach(),len(op.work)))
        return y,None,None,None,None,None

def records(log):
    return [dict(direction=name,send=x.detach().cpu().tolist(),recv=y.detach().cpu().tolist(),
                 requests=count)for name,x,y,count in log]
