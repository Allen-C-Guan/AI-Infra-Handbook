"""Read and redistribute real PhysicsNeMo tensors in a dedicated CPU environment."""
from world import *
from importlib.metadata import version
from torch.distributed.tensor import Shard,Replicate,DeviceMesh
from physicsnemo.domain_parallel import ShardTensor
import physicsnemo.domain_parallel as dp

def run(i,n,dev,p,seed,sync):
    assert n==2 and dev=='cpu'and not t.cuda.is_available()
    mesh=DeviceMesh('cpu',[0,1])
    x=t.arange(15,dtype=t.float32).view(5,3)
    cases={}
    for a in (3,1,4):
        b=5-a
        sh={0:[(a,3),(b,3)]}
        piece=x[0:a]if i==0 else x[a:]
        y=ShardTensor.from_local(piece.clone(),mesh,[Shard(0)],sharding_shapes=sh,global_shape=(5,3))
        with Capture()as c:z=y.full_tensor()
        equal(z,x)
        cases[str(a)]=dict(shape=list(y.shape),offset=y.offsets(0),local=y.to_local().tolist(),
            global_result=z.tolist(),events=c.rows)
    try:ShardTensor.from_local(piece.clone(),mesh,[Shard(0)],sharding_shapes='chunk',global_shape=(5,3))
    except ValueError as e:refused=str(e)
    else:raise AssertionError('shape mismatch should be caught')
    try:
        y=ShardTensor.from_local(piece.clone(),mesh,[Shard(0)])
        inferred={'shape':list(y.shape)}
    except (RuntimeError,AssertionError)as e:
        if not any(s in str(e).lower()for s in ['pinned','pin_memory','cuda']):raise
        inferred=dict(error=type(e).__name__,line=str(e).splitlines()[0])
    folder=Path(dp.__file__).parent
    files={k:sha((folder/k).read_bytes())for k in ('__init__.py','shard_tensor.py','_shard_tensor_spec.py',
        '_shard_redistribute.py','sync.py')}
    return dict(cases=cases,refused=refused,inferred=inferred,files=files,version=version('nvidia-physicsnemo'))
if __name__=='__main__':trial(run)
