"""Keep both endpoints and the returned edge state. Separate the first affine map."""
import torch as t,json,sys,gc
from pathlib import Path
from torch import Tensor
from torch.nn.functional import linear
from torch_geometric.nn import MessagePassing
from torch_geometric.typing import PairTensor,Size
from edges import join,inputs

class Exchange(MessagePassing):
    def __init__(self):
        super().__init__(aggr='sum',node_dim=0)
        self.seen=[]
    def forward(self,x:PairTensor,edge_index:Tensor,w:Tensor,size:Size):
        return self.propagate(edge_index,x=x,w=w,size=size)
    def message(self,x_i:Tensor,x_j:Tensor,w:Tensor):
        self.seen.append(dict(receiver=x_i.tolist(),sender=x_j.tolist()))
        return w[:,None]*(x_j-x_i)

def signed(name):
    x,i,j,w,g=inputs(join(name));net=Exchange()
    # Same endpoints on A. On B there are two independent tables.
    d=x if name=='A' else t.tensor([[3,0],[-1,0],[1,2],[0,4],[2,3]],dtype=x.dtype)
    v=net((x,d),t.stack([i,j]),w,(len(x),len(d)))
    gold=t.zeros_like(d).index_add(0,j,w[:,None]*(x[i]-d[j]))
    assert t.equal(gold,v)
    degree=t.zeros(len(d),dtype=x.dtype).index_add(0,j,w)
    split=t.zeros_like(d).index_add(0,j,w[:,None]*x[i])-degree[:,None]*d
    assert t.equal(gold,split)
    out=dict(net.seen[0],values=v.tolist(),row_sum=degree.tolist())
    if name=='B':
        try:net((x,d),t.stack([j,i]),w,(len(x),len(d)))
        except (IndexError,ValueError,RuntimeError)as err:out['reverse_error']=type(err).__name__
        else:raise AssertionError('invalid source row accepted')
    return out

def case(n=512,k=8,c=16,f=4,h=12):
    def make(rows,dim,offset):
        v=((t.arange(rows*dim)+offset)%13-6).double().reshape(rows,dim)/16
        return v.requires_grad_()
    idx=t.arange(n*k)
    return make(n,c,0),make(n*k,f,2),make(h,f+2*c,5),make(1,h,1).flatten().detach().requires_grad_(),(idx*17)%n,idx//k
def execute(args,kind):
    x,e,W,b,i,j=args
    if kind=='concat':
        z=linear(t.cat([e,x[i],x[j]],1),W,b)
    else:
        a,s,d=W.split([e.size(1),x.size(1),x.size(1)],1)
        fe=linear(e,a)
        fs=linear(x,s)
        fd=linear(x,d,b)
        z=fe+fs[i]+fd[j]
        if kind=='bias':z=z+b+b
    rows=x.new_zeros(len(x),len(b))
    msg=z.tanh()
    # Emit both the edge result and the aggregated node tensor.
    y=rows.index_add(0,j,z).tanh()if kind=='late'else rows.index_add(0,j,msg)
    return msg,y

def run(args,kind,log=None):
    msg,y=execute(args,kind)
    g1,g2=log
    return (msg,y,*t.autograd.grad((msg,y),args[:4],(g1,g2)))

def main(out):
    t.set_num_threads(1)
    a=case();n=len(a[0]);E=len(a[1]);h=len(a[3])
    g=tuple(t.arange(m*h).reshape(m,h).double().remainder(5)-2 for m in (E,n))
    def observed(kind):
        saved=[]
        def pack(v):
            saved.append([list(v.shape),v.untyped_storage().nbytes()])
            return v.detach()
        with t.autograd.graph.saved_tensors_hooks(pack,lambda t:t):z=run(a,kind,g)
        return z,saved
    ideal=run(a,'concat',g)
    data={}
    for kind in ['concat','split','bias','late']:
        got=run(a,kind,g);captured,slots=observed(kind)
        for v,u in zip(got,captured):t.testing.assert_close(v,u)
        err=[(u-v).abs().max().item() for u,v in zip(got,ideal)]
        assert (max(err)<1e-11)==(kind in ('concat','split'))
        del captured,got
        gc.collect()
        with t.profiler.profile(activities=[t.profiler.ProfilerActivity.CPU],profile_memory=True)as p:
            vals=run(a,kind,g)
        deltas=[ev.nbytes()for ev in sorted(p.profiler.kineto_results.events(),key=lambda v:v.start_ns())
                if ev.name()=='[memory]'and ev.nbytes()]
        import itertools
        data[kind]=dict(saved=slots,errors=err,peak=max(itertools.accumulate(deltas)),deltas=deltas)
        del vals
    # A nonlinear counterexample small enough to check without a network.
    def aggregate(x):return sum(max(v,0)for v in x)
    assert aggregate([2,-1])==2 and aggregate([1,0])==1
    log=dict(n=n,edges=E,hidden=h,cases=data,A=signed('A'),B=signed('B'))
    with out.open('x')as f:json.dump(log,f,indent=1)
    print([(k,v['peak'],max(v['errors']))for k,v in data.items()])
if __name__=='__main__':main(Path(sys.argv[1]))
