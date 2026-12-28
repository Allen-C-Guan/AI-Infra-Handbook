"""Inspect a pending sum and two different consumers of a four-way pair product."""
from world import *
from torch.distributed.tensor.debug import CommDebugMode
from torch.distributed.tensor import DeviceMesh,DTensor,Replicate,Shard,Partial
from torch.utils._python_dispatch import TorchDispatchMode

class Log(TorchDispatchMode):
    def __init__(self):self.ops=[]
    def __torch_dispatch__(self,f,types,args=(),kwargs=None):
        def desc(x):
            if isinstance(x,t.Tensor):return list(x.shape)
            if type(x)in (list,tuple):return [desc(v)for v in x]
            if type(x)in (str,int):return x
        v=f(*args,**(kwargs or {}))
        name=str(f)
        if 'c10d'in name or any(name.startswith('aten.'+k+'.')for k in ('mm','relu','slice','clone','constant_pad_nd','cat')):
            self.ops.append([name,desc(args[:3]),desc(v)])
        return v

def example():
    a=t.tensor([[2.,-1.,2.,1.],[-1.,3.,1.,-2.],[3.,2.,-1.,1.],[1.,-2.,2.,1.]])
    b=t.tensor([[1.,4.,0.,-1.],[1.,1.,1.,1.],[-1.,1.,0.,2.],[0.,2.,1.,0.]])
    return a,b

def run(i,n,dev,p,seed,sync):
    mesh=DeviceMesh('cpu'if dev=='cpu'else'npu',list(range(4)))
    def observe(fn):
        with Log() as log:
            q=fn()
            copy=q.to_local().clone()
        sync()
        with CommDebugMode()as debug:
            repeated=fn().to_local().clone();sync()
        assert t.equal(copy.cpu(),repeated.cpu())
        with t.autograd.profiler.profile(use_kineto=False,record_shapes=True)as prof:
            new=fn().to_local().clone();sync()
        assert t.equal(copy.cpu(),new.cpu())
        path=[[v.name,v.input_shapes]for v in prof.function_events if any(k in v.name.lower()for k in
            ('c10d','hccl','gloo:','relu','alltoall','all_to_all','shard_dim','redistribute'))]
        return q,dict(place=str(q.placements[0]),value=copy.cpu().tolist(),events=log.ops,
                      counts={str(k):int(v)for k,v in debug.get_comm_counts().items()},path=path)
    a,b=example()
    def make(tensor):
        return DTensor.from_local(tensor[:,i:i+1].contiguous().to(dev),mesh,[Shard(1)],run_check=False)
    x,y=make(a),make(b)
    base=a@b.T
    z,prod=observe(lambda:x@y.T)
    ref=a[:,i:i+1]@b[:,i:i+1].T
    assert isinstance(z.placements[0],Partial) and prod['value']==ref.tolist()
    whole,m=observe(lambda:z.redistribute(placements=[Replicate()]))
    chunk,r=observe(lambda:z.redistribute(placements=[Shard(0)]))
    _,g=observe(lambda:chunk.redistribute(placements=[Replicate()]))
    _,shift=observe(lambda:chunk.redistribute(placements=[Shard(1)]))
    _,u=observe(lambda:z.relu())
    _,v=observe(lambda:chunk.relu())
    assert m['value']==g['value']==base.tolist() and r['value']==base[i:i+1].tolist()
    assert shift['value']==base[:,i:i+1].tolist()
    assert u['value']==base.relu().tolist() and v['value']==base[i:i+1].relu().tolist()
    broken=z.to_local().relu()
    dist.all_reduce(broken)
    assert not t.equal(broken.cpu(),base.relu())
    return dict(product=prod,whole=m,row=r,copy=g,column=shift,front=u,after=v,
                wrong=broken.tolist(),ref=base.tolist())
if __name__=='__main__':trial(run)
