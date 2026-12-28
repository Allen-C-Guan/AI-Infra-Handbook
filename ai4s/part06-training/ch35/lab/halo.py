"""Replay four time segments of a two-domain ring. Explicit adjoint exchange."""
from world import *
from cost import timers,phases,measure
from functools import partial
def source(seed,rows,w,n,dev):
    g=t.Generator().manual_seed(seed)
    def make(shape):return t.randint(-4,5,shape,generator=g).float().to(dev)/16
    return make((2,rows,w)),make((2,rows,w)),make((n,2,1,w))
def local(x,remote,weight,force):
    left=t.cat([remote,x[:-1]],dim=0)
    return x+.125*t.tanh(weight*x+.25*left+force)
def reference(values):
    init,goal,ticks=values
    x=init.detach().double().requires_grad_()
    p=t.tensor(.5,dtype=t.float64,requires_grad=True)
    u=x
    for f in ticks:
        left=t.roll(u.reshape(-1,u.size(-1)),1,0).reshape_as(u)
        u=u+.125*t.tanh(p*u+.25*left+f.double())
    loss=(u-goal.double()).square().mean()/2
    dx,dp=t.autograd.grad(loss,(x,p))
    return u.detach(),dx,dp,p.detach()-dp/32

def exchange(i,x):
    parts=[t.empty_like(x)for _ in range(2)]
    dist.all_gather(parts,x.contiguous())
    return parts[1-i]
class Edge(t.autograd.Function):
    @staticmethod
    def forward(ctx,x,rec,j):
        ctx.rec=rec;ctx.j=j
        return rec.get(x,j)
    @staticmethod
    def backward(ctx,grad):
        rec=ctx.rec
        if rec.log is not None:rec.log.append(['return',ctx.j])
        return exchange(rec.i,grad.contiguous()),None,None
class Record:
    def __init__(self,i,name,ticks,log):
        self.i=i;self.name=name;self.ticks=ticks;self.log=log
        self.table={};self.phase='forward';self.pulls=0
    def get(self,x,j):
        if self.phase=='replay'and self.name in ('cache','wrong'):
            v=j if self.name=='cache'else j^1
            if self.log is not None:self.log.append(['reuse',j,v])
            return self.table[v]
        if self.log is not None:self.log.append([self.phase,j])
        z=exchange(self.i,x)
        if self.name in ('cache','wrong'):self.table[j]=z.detach()
        return z
    def read(self,j):
        if self.phase=='forward':self.pulls+=1
        return self.ticks[j,self.i]
def update(values,i,name,mark=None,log=None):
    raw,goal,ticks=values
    n=len(ticks)
    row=raw[i].detach().requires_grad_()
    p=row.new_tensor(.5,requires_grad=True)
    stream=Record(i,name,ticks,log)
    z=row
    saved=[]
    for j in range(n):
        if name=='plain':
            remote=Edge.apply(z[-1:],stream,j)
            z=local(z,remote,p,stream.read(j))
        else:
            with t.no_grad():
                if j%4==0:saved.append(z.detach())
                z=local(z,stream.get(z[-1:],j),p,stream.read(j))
    assert stream.pulls==n
    if name!='plain':z.requires_grad_()
    # Each device contributes half the global mean.
    loss=(z-goal[i]).square().mean()/4
    if mark:mark('forward')
    out=z.detach()
    if name=='plain':dx,dw=t.autograd.grad(loss,(row,p))
    else:
        dx,=t.autograd.grad(loss,z)
        dw=t.zeros_like(p)
        stream.phase='replay'
        for k in reversed(range(0,n,4)):
            a=saved.pop().requires_grad_()
            y=a
            for j in range(k,k+4):
                remote=Edge.apply(y[-1:],stream,j)
                y=local(y,remote,p,stream.read(j))
            dx,d=t.autograd.grad(y,(a,p),dx)
            dw=dw+d
    assert stream.pulls==n
    if mark:mark('gradient')
    if log is not None:log.append(['sum',n])
    dist.all_reduce(dw)
    if mark:mark('reduce')
    w=p.detach()-dw/32
    if mark:mark('update')
    owned=sum(x.untyped_storage().nbytes()for x in stream.table.values())
    return out,dx,dw,w,stream.pulls,owned
def run(i,n,dev,path,seed,sync):
    assert n==2
    cases={}
    for width in (16,1024):
        length=16;rows=8
        data=source(seed,rows,width,length,dev)
        y,x,p,w=reference(source(seed,rows,width,length,'cpu'))
        ref=(y[i],x[i],p,w)
        evidence={}
        for k in ('plain','cache','exchange','wrong'):
            log=[]
            v=update(data,i,k,log=log)
            sync()
            err=[float((q.detach().cpu().double()-g).abs().max())for q,g in zip(v[:4],ref)]
            if k!='wrong':
                for q,g in zip(v[:4],ref):t.testing.assert_close(q.cpu().double(),g,rtol=2e-4,atol=1e-6)
            else:assert err[0]<1e-6 and max(err[1:])>1e-8,err
            evidence[k]=dict(events=log,error=err,values=[stamp(r)for r in v[:4]],reads=v[4],cache=v[5])
            del v
        jobs={k:partial(update,data,i,k)for k in ('plain','cache','exchange')}
        if dev!='cpu':
            for name,f in jobs.items():
                sync();dist.barrier();sync()
                evidence[name].update(peak=measure(f),phases=phases(f))
        times=timers(jobs,sync,seed+width,2,7,dist.barrier)
        cases[str(width)]=dict(times=times,evidence=evidence,rows=rows,length=length)
    return dict(cases=cases)
if __name__=='__main__':trial(run)
