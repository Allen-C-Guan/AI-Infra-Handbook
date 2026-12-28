"""Run two real, intentionally tiny PhysicsNeMo edge blocks in the CPU model environment."""
from pathlib import Path
import sys,hashlib,json,importlib.metadata
import torch as t
from torch_geometric.data import Data
import physicsnemo
from physicsnemo.nn.module.gnn_layers.mesh_edge_block import MeshEdgeBlock

def run(split):
    m=MeshEdgeBlock(1,1,1,1,1,t.nn.ReLU(),None,do_concat_trick=split)
    h=m.edge_mlp
    params=([h.lin_efeat,h.lin_src,h.lin_dst]if split else [h.model[0].weight])
    bias=h.bias if split else h.model[0].bias
    with t.no_grad():
        for p,w in zip(params,t.tensor([[1.,2.,-1.]]).chunk(len(params),dim=1)):
            p.copy_(w)
        bias.fill_(3.)
        h.model[-1].weight.fill_(1.)
        h.model[-1].bias.zero_()
    seen=[]
    hook=h.register_forward_hook(lambda mod,inputs,out:seen.append([type(mod).__name__,out.tolist()]))
    e=t.tensor([[1.],[2.]],requires_grad=True)
    x=t.tensor([[2.],[7.]],requires_grad=True)
    g=Data(edge_index=t.tensor([[0,1],[1,0]]),num_nodes=2)
    y,_=m(e,x,g)
    gradients=t.autograd.grad(y,(e,x,bias,*params),grad_outputs=t.tensor([[1.],[2.]]))
    hook.remove()
    return dict(seen=seen,output=y.tolist(),edge=gradients[0].tolist(),nodes=gradients[1].tolist(),
         bias=gradients[2].tolist(),weights=t.cat(gradients[3:],dim=1).tolist(),keys=list(m.state_dict()))

if __name__=='__main__':
    t.set_num_threads(1)
    root=Path(physicsnemo.__file__).parent
    out=dict(versions={k:importlib.metadata.version(k)for k in ('torch','torch-geometric','nvidia-physicsnemo')},
        files={k:hashlib.sha256((root/'nn/module/gnn_layers'/k).read_bytes()).hexdigest()
               for k in ['mesh_edge_block.py','mesh_graph_mlp.py','utils.py']},
        normal=run(False),split=run(True))
    for k in ['output','edge','nodes','bias','weights']:assert out['normal'][k]==out['split'][k]
    with Path(sys.argv[1]).open('x')as f:json.dump(out,f,indent=1)
    print('two upstream blocks',out['normal']['output'])
