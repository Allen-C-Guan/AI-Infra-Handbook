"""Four ranks. Transport flat real buffers; make every first-order adjoint explicit."""
from reference import *
from torch.autograd.function import once_differentiable
from contextlib import nullcontext

def region(trace,name):
    return t.profiler.record_function('course05/'+name)if trace else nullcontext()
def swap(x,send,recv):
    out=x.new_empty(sum(recv))
    if len(set(send+recv))==1:dist.all_to_all_single(out,x)
    else:dist.all_to_all_single(out,x,recv,send)
    return out

class Exchange(t.autograd.Function):
    @staticmethod
    def forward(ctx,x,send,recv):
        ctx.reverse=recv,send
        return swap(x,send,recv)
    @staticmethod
    @once_differentiable
    def backward(ctx,v):return swap(v.contiguous(),*ctx.reverse),None,None

class Turn:
    def __init__(self,p,r,axis):
        self.axis=axis
        self.r=r
        self.w=cuts(p.w)
        self.a=cuts(p.shape[axis])
        m=p.plan(axis)
        self.send=m[r]
        self.recv=[row[r]for row in m]
        self.equal=len(set(sum(m,[])))==1
    def __call__(self,x,reverse=False):
        s,j,split,join,tx,rx=self.axis,2,self.a,self.w,self.send,self.recv
        if reverse:s,j,split,join,tx,rx=j,s,join,split,rx,tx
        if self.equal:
            packed=x.unflatten(s,(4,-1)).movedim(s,0).contiguous().view(-1)
        else:packed=t.cat([v.reshape(-1) for v in x.split(split,dim=s)])
        flat=Exchange.apply(packed,tx,rx) if packed.requires_grad else swap(packed,tx,rx)
        shape=list(x.shape)
        shape[s]=split[self.r]
        if self.equal:
            return flat.view(4,*shape).movedim(0,j).flatten(j,j+1).contiguous()
        pieces=[]
        for n,v in zip(join,flat.split(rx),strict=True):
            shape[j]=n
            pieces.append(v.view(shape))
        return t.cat(pieces,j)

def summed(x):
    z=x.contiguous().clone()
    dist.all_reduce(z)
    return z
class Shared(t.autograd.Function):
    @staticmethod
    def forward(ctx,x):return summed(x)
    @staticmethod
    @once_differentiable
    def backward(ctx,v):return summed(v)
def combine(x):
    if x.requires_grad:return Shared.apply(x)
    dist.all_reduce(x)
    return x

class Faces:
    def __init__(self,r,axis):
        self.axis=axis
        self.peers={}
        if r or axis==2:self.peers[(r-1)%4]=0
        if r<3 or axis==2:self.peers[(r+1)%4]=-1
        self.sorted=sorted(self.peers)
        self.seg=[int(i in self.peers) for i in range(4)]
    def pack(self,x):
        return t.stack([x.select(self.axis,self.peers[i]) for i in self.sorted])
    def launch(self,x,method):
        # Within either direction, index buffers by the peer's global rank.
        out=t.empty_like(x)
        if method=='compact':
            work=[dist.all_to_all_single(out,x,self.seg,self.seg,async_op=True)]
        elif method=='direct':
            ops=[]
            for i,peer in enumerate(self.sorted):
                ops.extend([dist.P2POp(dist.irecv,out[i],peer),dist.P2POp(dist.isend,x[i],peer)])
            work=dist.batch_isend_irecv(ops)
        else:raise KeyError(method)
        return Ticket(x,out,work,self,method)
    def add(self,x,recv):
        pair={self.peers[i]:recv[j].unsqueeze(self.axis)for j,i in enumerate(self.sorted)}
        low=pair[0] if 0 in pair else x[:,:1]
        high=pair[-1] if -1 in pair else x[:,-1:]
        q=t.cat([low,x,high],dim=self.axis)
        n=x.size(self.axis)
        return q.narrow(self.axis,0,n)+q.narrow(self.axis,2,n)

class Ticket:
    def __init__(self,x,out,work,plan,method):
        self.keep=x
        self.out=out
        self.work=work
        self.plan=plan
        self.method=method
    def finish(self):
        assert self.work is not None
        for handle in self.work:handle.wait()
        self.work=None
        return self.out
    def receive(self):
        if self.keep.requires_grad:return ReturnEdge.apply(self.keep,self)
        return self.finish()

class ReturnEdge(t.autograd.Function):
    @staticmethod
    def forward(ctx,local,call):
        ctx.plan=call.plan;ctx.method=call.method
        return call.finish()
    @staticmethod
    @once_differentiable
    def backward(ctx,v):
        return ctx.plan.launch(v.contiguous(),ctx.method).finish(),None

def fft(x,mask):
    h=t.view_as_real(t.fft.rfft(x,dim=-1))
    return t.fft.irfft(t.view_as_complex(h*mask),n=x.size(-1),dim=-1)
class Project(t.autograd.Function):
    @staticmethod
    def forward(ctx,x,mask):
        ctx.save_for_backward(mask)
        return fft(x,mask)
    @staticmethod
    @once_differentiable
    def backward(ctx,v):
        # A fixed real even passband is an orthogonal projector.
        mask,=ctx.saved_tensors
        return fft(v.contiguous(),mask),None

class Basis:
    def __init__(self,p,r,dev,zero=False):
        phase=2*t.pi*t.arange(p.w,dtype=t.float64)/p.w
        self.shard=r is not None
        if self.shard:phase=phase[sl(cuts(p.w),r)]
        if zero:phase=phase-phase[0]
        basis=[t.ones_like(phase)]
        for k in range(1,p.k):
            basis.extend([(k*phase).cos(),(k*phase).sin()])
        a=t.stack(basis,1)
        b=a.T.contiguous()
        b[1:]*=2
        self.a=a.float().to(dev)
        self.b=(b/p.w).float().to(dev)
        self.size=4*(a.numel()+b.numel())
    def __call__(self,x,broken=False):
        local=x.flatten(0,1)@self.a
        z=combine(local.detach() if broken else local) if self.shard else local
        return (z@self.b).reshape_as(x)
