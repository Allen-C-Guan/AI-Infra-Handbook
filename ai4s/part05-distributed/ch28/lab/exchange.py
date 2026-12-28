"""Target-owned graph rows, a frozen table per generation, first derivatives only."""
from world import *
from plans import Graph,build,verify,tiny,choose,ring,ints,report,signature,stats,np,owner_at
from dataclasses import dataclass
class Packet(t.autograd.Function):
    @staticmethod
    def forward(ctx,block,source,dest):
        ctx.source=source;ctx.dest=dest
        out=block.new_empty((sum(dest),block.shape[1]))
        dist.all_to_all_single(out,block.contiguous(),list(dest),list(source))
        return out
    @staticmethod
    def backward(ctx,g):
        x=g.new_empty((sum(ctx.source),g.shape[1]))
        dist.all_to_all_single(x,g.contiguous(),list(ctx.source),list(ctx.dest))
        return x,None,None

def tensor(v,dev):
    return t.from_numpy(np.array(v,copy=True)).to(dev)
class Operator:
    def __init__(self,g,tables,i,dev,generation=0):
        a=tables[i]
        self.generation=generation
        self.own=a.own
        self.edges=a.rows
        self.src=tensor(a.source,dev)
        self.dst=tensor(a.target,dev)
        self.index=tensor(a.transmit,dev)
        self.weight=tensor(g.weight[a.rows],dev)
        self.source=(0,len(a.transmit))if i==0 else (len(a.transmit),0)
        self.dest=(0,len(a.receive))if i==0 else (len(a.receive),0)
    def persistent(self):
        return sum(a.numel()*a.element_size()for a in (self.src,self.dst,self.index,self.weight))
    def packed(self,x):return x.index_select(0,self.index)
    def pull(self,z):return Packet.apply(z,self.source,self.dest)
    def finish(self,x,ghost,w):
        source=t.cat((x,ghost)).index_select(0,self.src)
        return (x*.5).index_add_(0,self.dst,source*w[:,None])
    def __call__(self,x,generation=0,w=None):
        if generation!=self.generation:raise ValueError('stale plan')
        if len(x)!=len(self.own):raise ValueError('local rows')
        return self.finish(x,self.pull(self.packed(x)),self.weight if w is None else w)

def features(n,c,frame=0):
    z=t.arange(n*c).reshape(n,c)
    return (((z*7+3*(z//c)+frame*5)%31-15).float()/16,
            ((z*13+7*(z//c)+frame*3)%19-9).float()/8)
def cpu_reference(g,x,h):
    # No exchange; a single global tensor in original order; independent FP64 formulas.
    a=x.double();b=h.double()
    s=tensor(g.src,'cpu');d=tensor(g.dst,'cpu');w=tensor(g.weight,'cpu').double()
    y=(a*.5).index_add_(0,d,a[s]*w[:,None])
    dx=(b*.5).index_add_(0,s,b[d]*w[:,None])
    dw=(a[s]*b[d]).sum(1)
    return tuple(v.float()for v in (y,dx,dw))
def input_for(op,x,h):
    return x[op.own].to(op.src.device),h[op.own].to(op.src.device)
def make_task(op,x,h,train):
    if not train:return lambda:(op(x),)
    a=x.detach().requires_grad_();w=op.weight.detach().requires_grad_()
    def work():
        y=op(a,w=w)
        return y,*t.autograd.grad(y,(a,w),h)
    return work
def oracle_for(op,oracle,train):
    y,g,w=oracle
    return (y[op.own],g[op.own],w[op.edges])if train else (y[op.own],)
def verify_all(task,reference):
    return [equal(found,want)for found,want in zip(task(),reference,strict=True)]
def levels(g,root,distance):
    hit={root};result=[sorted(hit)]
    for _ in range(distance):
        hit=hit|{int(d)for s,d in zip(g.src,g.dst)if int(s)in hit}
        result.append(sorted(hit))
    return result
def check_hops(i,dev):
    g=tiny();plans=build(g,choose(g,'node'))
    op=Operator(g,plans,i,dev)
    x=t.zeros(g.n,1,device=dev);x[0]=1
    value=x[op.own.tolist()]
    chain=[]
    for level,hit in enumerate(levels(g,0,4)):
        true=[u for u in hit if u in plans[i].own]
        got=[int(j)for j,v in zip(plans[i].own,value.cpu().flatten())if v!=0]
        assert true==got
        chain.append([level,got,value.cpu().flatten().tolist()])
        if level!=4:value=op(value)
    return chain
def run(i,n,dev,p,seed,sync):
    g=tiny();x=t.tensor([1.,2,4,8,16,32])[:,None];h=t.tensor([2.,3,5,7,11,13])[:,None]
    oracle=cpu_reference(g,x,h)
    cases={}
    for layout,bits in [('abc',[0,0,0,1,1,1]),('aef',[0,1,1,1,0,0])]:
        owner=ints(bits)
        for kind in ('edge','once'):
            for shuffled in (False,True):
                z=build(g,owner,kind,ints([4,1,5,3,0,2])if shuffled else None)
                verify(g,z)
                op=Operator(g,z,i,dev)
                a,b=input_for(op,x,h)
                task=make_task(op,a,b,True)
                gold=oracle_for(op,oracle,True)
                got=verify_all(task,gold)
                with t.autograd.profiler.profile(use_kineto=False)as trace:
                    result=task();sync()
                ops=[v.name for v in trace.function_events if any(k in v.name.lower()for k in ('hccl','all_to_all','alltoall','index_add','packet'))]
                assert all(equal(v,w)for v,w in zip(result,gold,strict=True))
                cases[f'{layout}/{kind}/{int(shuffled)}']=dict(plan=z[i].store(True),results=got,
                     values=[v.cpu().detach().ravel().tolist()for v in result],calls=ops)
    # The local order changed, the old address map was mistakenly reused. Lengths still match.
    owner=choose(g,'node');old=build(g,owner);new=build(g,owner,order=ints([2,1,0,5,4,3]))
    op=Operator(g,old,i,dev)
    bad=op(x[new[i].own].to(dev)).cpu()
    err=float((bad-oracle[0][new[i].own]).abs().max())
    assert err>0
    ok=Operator(g,new,i,dev,1)
    try:op(x[new[i].own].to(dev),1)
    except ValueError as e:reject=str(e)
    else:raise AssertionError('stale not caught')
    equal(ok(x[new[i].own].to(dev),1),oracle[0][new[i].own])
    return dict(cases=cases,x=x.ravel().tolist(),h=h.ravel().tolist(),ref=[z.ravel().tolist() for z in oracle],
         hop=check_hops(i,dev),wrong=bad.ravel().tolist(),gap=err,refused=reject)
if __name__=='__main__':trial(run)
