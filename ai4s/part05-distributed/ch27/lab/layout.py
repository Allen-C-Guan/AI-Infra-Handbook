"""Compare local ownership, the pending sum and the communication that resolves it."""
from world import *
from torch.distributed.tensor.debug import CommDebugMode
from torch.distributed.tensor import DTensor,Shard,Replicate,Partial,distribute_tensor,DeviceMesh

def run(i,n,dev,p,seed,sync):
    assert n==2
    mesh=DeviceMesh('cpu' if dev=='cpu'else'npu',[0,1])
    desc=mat()
    x,w=(t.tensor(desc[k]).to(dev)for k in ['x','w'])
    expected=t.tensor(desc['full'])
    xv=distribute_tensor(x,mesh,[Shard(1)])
    wv=distribute_tensor(w,mesh,[Shard(0)])
    def inspect(f):
        with Capture()as c:
            a=f();v=a.to_local().clone()
        sync()
        with CommDebugMode() as m:
            other=f().to_local().clone()
        sync()
        equal(other,v.detach().cpu())
        counts={str(k):int(q) for k,q in m.get_comm_counts().items()}
        with t.autograd.profiler.profile(use_kineto=False) as prof:
            again=f().to_local().clone();sync()
        equal(again,v.detach().cpu())
        path=[[e.name,e.input_shapes]for e in prof.function_events
            if any(s in e.name.lower()for s in ('c10d','gloo:','hccl','relu','aten::mm','alltoall','all_to_all','shard_dim','redistribute'))]
        return a,dict(place=str(a.placements[0]),local=v.cpu().tolist(),shape=list(a.shape),events=c.rows,
                      counts=counts,path=path)
    z,out=inspect(lambda:xv@wv)
    assert isinstance(z.placements[0],Partial)and out['local']==desc['parts'][i]
    rows={'product':out}
    for key,place in [('copy',Replicate()),('row',Shard(0))]:
        v,rows[key]=inspect(lambda:z.redistribute(placements=[place]))
        equal(v.to_local(),expected if key=='copy'else expected[i:i+1])
    relu,rows['relu']=inspect(lambda:z.relu())
    equal(relu.full_tensor(),expected.relu())
    linear,rows['scale']=inspect(lambda:z*2.)
    equal(linear.full_tensor(),expected*2)
    # This route deliberately moves a nonlinear operation across an unresolved sum.
    wrong=z.to_local().relu().clone()
    dist.all_reduce(wrong)
    assert wrong.cpu().tolist()==desc['before']and desc['before']!=desc['after']
    data=t.arange(15,dtype=t.float32).reshape(5,3)
    a=distribute_tensor(data.to(dev),mesh,[Shard(0)])
    full,rows['gather']=inspect(lambda:a.redistribute(placements=[Replicate()]))
    equal(full.to_local(),data)
    b,rows['reshard']=inspect(lambda:a.redistribute(placements=[Shard(1)]))
    equal(b.to_local(),data.chunk(n,1)[i])
    return dict(local=a.to_local().cpu().tolist(),rows=rows,wrong=wrong.cpu().tolist(),
                inputs=[v.to_local().cpu().tolist()for v in (xv,wv)])
if __name__=='__main__':trial(run)
