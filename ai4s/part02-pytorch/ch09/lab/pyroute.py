"""The same PyG layer with a dense edge list, PyTorch COO and PyTorch CSR."""
from pathlib import Path
import json,sys,inspect,hashlib
import torch as t
import torch_geometric as pyg
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import spmm
from torch_geometric.data import HeteroData,Batch
from torch import Tensor
from torch_geometric.typing import Adj,Size,OptTensor
from edges import join,inputs,prepare,digest
from observe import inspect_case,operations

class Weighted(MessagePassing):
    def __init__(self):
        super().__init__(aggr='sum',flow='source_to_target',node_dim=0)
    def forward(self,x:Tensor,edge_index:Adj,edge_weight:OptTensor,size:Size)->Tensor:
        return self.propagate(edge_index,x=x,edge_weight=edge_weight,size=size)
    def message(self,x_j:Tensor,edge_weight:OptTensor)->Tensor:
        assert edge_weight is not None
        return x_j*edge_weight.view(-1,1)
    def message_and_aggregate(self,adj_t:Adj,x:Tensor)->Tensor:
        return spmm(adj_t,x,reduce='sum')

def sample(name):
    q=join(name);x,i,j,w,g=inputs(q)
    h=HeteroData()
    h['site'].x=x;h['cell'].num_nodes=len(g)
    h['site','to','cell'].edge_index=t.stack([i,j])
    h['site','to','cell'].edge_weight=w
    return h

def batchcheck():
    h=Batch.from_data_list([sample('A'),sample('B')])
    x,i,j,w,g=inputs(join('AB'))
    assert t.equal(h['site','to','cell'].edge_index,t.stack([i,j]))
    assert t.equal(h['site','to','cell'].edge_weight,w)
    assert t.equal(h['site'].x,x)and h['cell'].num_nodes==len(g)
    return dict(source=h['site'].ptr.tolist(),target=h['cell'].ptr.tolist())

def main(out):
    t.set_num_threads(1)
    net=Weighted()
    result={};hooks=[]
    def listen(label):
        def record(module,ins,out):hooks.append([label,list(out.shape)])
        return record
    for label in ('message','aggregate','message_and_aggregate'):
        getattr(net,'register_'+label+'_forward_hook')(listen(label))
    for name in ['A','B','AB','BA']:
        q=join(name);x,i,j,w,g=inputs(q);edge=t.stack([i,j]);size=(len(x),len(g));rows=prepare(i,j,*size)
        case={}
        for tag in ('plain','coo','csr','sorted'):
            def call(x,w):
                if tag=='plain':return net(x,edge,w,size)
                if tag=='sorted':return net(x,edge[:,rows.perm],w[rows.perm],size)
                return net(x,getattr(rows,tag)(w),None,size)
            hooks.clear()
            obs=inspect_case(q,call)
            obs['hooks']=hooks.copy()
            if name=='B':obs['ops']=operations(q,call)
            case[tag]=obs
        result[name]=case
    paths=[Path(pyg.__file__).parent/n for n in ('nn/conv/message_passing.py','nn/conv/propagate.jinja',
                                                     'nn/conv/collect.jinja','utils/_spmm.py')]
    receipt=dict(torch=t.__version__,pyg=pyg.__version__,digest=digest,cases=result,
        generated=net.propagate.__module__,params=net._user_args,fused_params=net._fused_user_args,
        source={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},batch=batchcheck())
    with out.open('x')as f:json.dump(receipt,f,indent=1)
    for k,val in result['B'].items():print(k,val['hooks'],val['events'],val['node'])
if __name__=='__main__':main(Path(sys.argv[1]))
