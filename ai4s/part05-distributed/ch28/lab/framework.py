"""Probe an actual installed entry before using it as a comparison."""
from pathlib import Path
from importlib.metadata import version
import inspect,sys,json
from sources import sha
def evidence(obj):
    f=Path(inspect.getfile(obj))
    return [f.name,sha(f.read_bytes())]
def model():
    from physicsnemo.models.graphcast.graph_cast_net import GraphCastNet
    from physicsnemo.domain_parallel import ShardTensor
    # No simulated PyG or replacement layer.
    try:GraphCastNet(partition_size=2,graph_backend='pyg')
    except NotImplementedError as e:
        if 'Distributed mode'not in str(e):raise
        reason=str(e)
    else:raise AssertionError('recheck version: unexpectedly accepted')
    return dict(physicsnemo=version('nvidia-physicsnemo'),source=evidence(GraphCastNet),
          shard=evidence(ShardTensor),reason=reason)
def pyg(root,require):
    import torch as t,torch_geometric as pkg
    from torch_geometric.distributed import Partitioner
    from torch_geometric.loader import ClusterData
    from torch_geometric.data import Data
    n=6
    s=t.arange(n);pair=t.stack((s,(s+1)%n))
    z=t.cat((pair,pair.flip(0)),dim=1)
    inputs=Data(x=(s*10)[:,None],edge_index=z,edge_attr=t.arange(2*n)[:,None],num_nodes=n)
    out=dict(version=pkg.__version__,src=evidence(ClusterData),part=evidence(Partitioner),
        plugins=[pkg.typing.WITH_TORCH_SPARSE,pkg.typing.WITH_METIS])
    try:q=ClusterData(inputs,2,sparse_format='csc',keep_inter_cluster_edges=True)
    except ImportError as err:
        if require:raise
        return dict(**out,error=str(err))
    parts=q.partition
    result={}
    for keep in (True,False):
        items=[];q.keep_inter_cluster_edges=keep
        for i in range(2):
            portion=q[i]
            a,b=parts.partptr[i:i+2]
            node=parts.node_perm[a:b]
            r,c=portion.edge_index
            row=parts.node_perm[r] if keep else node[r]
            col=node[c]
            ids=portion.edge_attr[:,0]
            assert t.equal(t.stack([row,col]),z[:,ids])
            assert t.equal(portion.x,inputs.x[node])
            items.append(dict(own=node.tolist(),row=r.tolist(),col=c.tolist(),edges=ids.tolist(),
                           source=row.tolist(),destination=col.tolist()))
        result[str(keep)]=items
    folder=root/'generated'
    Partitioner(inputs,2,str(folder)).generate_partition()
    def reopen(path):return t.load(folder/path,map_location='cpu',weights_only=True)
    vid=reopen('node_map.pt');eid=reopen('edge_map.pt')
    generated=[]
    for rank in (0,1):
        info=reopen('part_'+str(rank)+'/graph.pt')
        src,dst,ids=(info[k]for k in ('row','col','edge_id'))
        assert t.equal(z[:,ids],t.stack([src,dst])) and (vid[dst]==rank).all()
        assert (eid[ids]==rank).all() and (dst[1:]>=dst[:-1]).all()
        generated.append([v.tolist()for v in (src,dst,ids)])
    assert sorted(generated[0][2]+generated[1][2])==list(range(12))
    out.update(perm=parts.node_perm.tolist(),edge_perm=parts.edge_perm.tolist(),
      ptr=parts.partptr.tolist(),clusters=result,export=generated,vid=vid.tolist(),eid=eid.tolist())
    if pkg.typing.WITH_TORCH_SPARSE:out.update(sparse=version('torch-sparse'),scatter=version('torch-scatter'))
    return out
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    path=Path(sys.argv[1]).resolve()
    path.mkdir()
    rec=model()if '--model'in sys.argv else pyg(path,'--native'in sys.argv)
    with (path/'result.json').open('x')as f:json.dump(rec,f,indent=1)
