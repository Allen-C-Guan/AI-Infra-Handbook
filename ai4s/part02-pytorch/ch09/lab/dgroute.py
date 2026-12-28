"""Isolated DGL 1.1.3 CPU environment. No timings ranked against the PyG wheel."""
import os,sys,json,hashlib
from pathlib import Path
os.environ['DGLBACKEND']='pytorch'
import torch as t
import dgl
import dgl.function as F
from edges import inputs,join,digest
from observe import inspect_case,operations

etype=('site','contributes','cell')
def graph(name):
    x,i,j,w,g=inputs(join(name))
    return dgl.heterograph({etype:(i,j)},num_nodes_dict={'site':len(x),'cell':len(g)})

def main(out):
    t.set_num_threads(1)
    all_cases={};shapes=[]
    def send(e):
        z=e.src['x']*e.data['w']
        shapes.append(['messages',list(z.shape)])
        return {'m':z}
    def reduce(nodes):
        z=nodes.mailbox['m']
        shapes.append(['mailbox',list(z.shape)])
        return {'y':z.sum(dim=1)}
    for name in ('A','B','AB','BA'):
        q=join(name)
        g=dgl.batch([graph(n)for n in name])
        x,i,j,w,h=inputs(q)
        src,dst=g.edges(etype=etype,order='eid')
        assert t.equal(src,i) and t.equal(dst,j)
        assert len(x)==g.num_nodes('site')and len(h)==g.num_nodes('cell')
        routes={}
        for tag in ('builtin','message_udf','reduce_udf','both_udf'):
            def call(x,w):
                with g.local_scope():
                    g.srcdata['x']=x;g.edata['w']=w[:,None]
                    m=F.u_mul_e('x','w','m') if tag in ('builtin','reduce_udf') else send
                    r=F.sum('m','y') if tag in ('builtin','message_udf') else reduce
                    g.update_all(m,r)
                    return g.dstdata['y']
            shapes.clear()
            obs=inspect_case(q,call)
            obs['shapes']=shapes.copy()
            if name=='B':obs['ops']=operations(q,call)
            routes[tag]=obs
        all_cases[name]=dict(routes=routes,src_counts=g.batch_num_nodes('site').tolist(),
            dst_counts=g.batch_num_nodes('cell').tolist(),edges=g.batch_num_edges(etype).tolist())
    root=Path(dgl.__file__).parent
    source={name:hashlib.sha256((root/name).read_bytes()).hexdigest()for name in
        ('heterograph.py','core.py','ops/spmm.py','backend/pytorch/sparse.py','_sparse_ops.py')}
    info=dict(torch=t.__version__,dgl=dgl.__version__,digest=digest,cases=all_cases,source=source)
    with out.open('x')as f:json.dump(info,f,indent=1)
    for k,v in all_cases['B']['routes'].items():print(k,v['shapes'],v['node'],v['events'])
if __name__=='__main__':main(Path(sys.argv[1]))
