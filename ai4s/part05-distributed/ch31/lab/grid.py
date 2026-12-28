"""Feature-sharded pair contributions. Measure the terminal shape that the caller actually asked for."""
from letters import *
from torch.autograd.function import once_differentiable
def table_inputs(n,k,d,seed):
    gen=t.Generator().manual_seed(seed)
    def sample(*s):return t.randint(-2,3,s,generator=gen).float()/4
    return sample(n,k),sample(n,k),sample(n,d),sample(n,d)

class Merge(t.autograd.Function):
    @staticmethod
    def forward(ctx,x,row):
        ctx.row=row
        if row:return parts(x)
        out=x.clone()
        dist.all_reduce(out)
        return out
    @staticmethod
    @once_differentiable
    def backward(ctx,v):
        if ctx.row:return allrows(v,4),None
        out=v.contiguous().clone()
        dist.all_reduce(out)
        return out,None

def compare(a,b):
    a=a.detach().cpu()
    assert a.shape==b.shape and t.isfinite(a).all()
    diff=float((a-b).abs().max())
    assert diff<.002,(diff,a.shape)
    return dict(error=diff,sha=stamp(a)['sha'],shape=list(a.shape))

def reference(inp,nonlinear,grad=False):
    a,b,v,h=inp
    x,y,w=[q.detach().requires_grad_(grad)for q in (a,b,v)]
    z=(x@ y.T)
    if nonlinear:z=z.relu()
    out=z@w
    if not grad:return (out,)
    return out.detach(),*t.autograd.grad(out,(x,y,w),h)

class Layer:
    def __init__(self,values,i,dev):
        self.i=i
        a,b,v,g=values
        self.n,self.k=a.shape;self.d=v.shape[1]
        assert self.n%4==self.k%4==0
        self.values=[q.contiguous().to(dev)for q in (a.chunk(4,1)[i],b.chunk(4,1)[i],v,g.chunk(4)[i])]
    def program(self,method,nl=True,all_ranks=False,grad=False):
        assert method in ('whole','cut','rows','post','factor','bad')
        assert not (method in ('post','factor') and nl)
        assert not (all_ranks and (grad or method=='cut'))
        def take(z):return z.chunk(4)[self.i]
        def compute():
            x,y,w,g=self.values
            if grad:x,y,w=(q.detach().requires_grad_()for q in (x,y,w))
            def add(u,split):
                if grad:return Merge.apply(u,split)
                if split:return parts(u)
                dist.all_reduce(u)
                return u
            if method=='factor':
                result=add(x@(y.T@w),True)
            else:
                local=x@y.T
                if method=='post':
                    result=add(local@w,True)
                else:
                    combined=add(local.relu() if method=='bad' else local,method in ('rows','bad'))
                    if method=='cut':combined=take(combined)
                    if nl and method!='bad':combined=combined.relu()
                    result=combined@w
            if method=='whole':
                if not all_ranks:result=take(result).clone()
            elif all_ranks:result=allrows(result,4)
            if not grad:return (result,)
            dx,dy,dw=t.autograd.grad(result,(x,y,w),g)
            dist.all_reduce(dw)
            return result.detach(),dx,dy,dw
        return compute
    def check(self,expected,all_ranks):
        y=expected[0]
        values=[y if all_ranks else y.chunk(4)[self.i]]
        if len(expected)>1:
            values.extend([a.chunk(4,1)[self.i]for a in expected[1:3]])
            values.append(expected[3])
        return values

def assess(i,dev,seed,sync,n,k,d,nl=True,all_ranks=False,grad=False):
    inp=table_inputs(n,k,d,seed)
    ls=Layer(inp,i,dev)
    ref=ls.check(reference(inp,nl,grad),all_ranks)
    methods=['whole','rows'] if all_ranks else ['whole','cut','rows']
    if not nl:methods+=['post','factor']
    jobs={q:ls.program(q,nl,all_ranks,grad)for q in methods}
    ts=clocks(jobs,sync,seed,15 if dev!='cpu' else 7,3)
    checks={q:[compare(z,y)for z,y in zip(f(),ref,strict=True)]for q,f in jobs.items()}
    bad={}
    if nl:
        out=ls.program('bad',True,all_ranks,grad)()
        bad=[float((u.detach().cpu()-v).abs().max())for u,v in zip(out,ref)]
        assert bad[0]>0
    return dict(shape=[n,k,d],nonlinear=nl,replicated=all_ranks,grad=grad,
                inputs=list(map(stamp,inp)),times=ts,checks=checks,wrong=bad,
                peak=measure(jobs,sync)if dev!='cpu' else {})

def run(i,n,dev,p,seed,sync):
    cases={}
    for tag,sz in [('small',128),('field',1024),('wide',2048)]:
        for request in ('tile','copy','linear'):
            cases[tag+'/'+request]=assess(i,dev,seed+sz,sync,sz,128,16,request!='linear',request=='copy')
    return dict(cases=cases)
if __name__=='__main__':trial(run)
