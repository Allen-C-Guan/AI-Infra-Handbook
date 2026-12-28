"""Real NVIDIA PhysicsNeMo 2.2.2, PyG route, two message-passing rounds."""
from problem import *
import importlib.metadata as md
import types
from torch_geometric.data import Data
from physicsnemo.models.meshgraphnet import MeshGraphNet
from physicsnemo.nn.module.gnn_layers.mesh_graph_mlp import MeshGraphEdgeMLPSum,MeshGraphEdgeMLPConcat
from cylinder import mesh,record,frames
import numpy as np
def version():
    z={k:md.version(k)for k in ['nvidia-physicsnemo','torch','torch-scatter','torch-geometric','numpy']}
    assert z['nvidia-physicsnemo']=='2.2.2'
    root=Path(__import__('physicsnemo').__file__).parent
    files=['models/meshgraphnet/meshgraphnet.py']+['nn/module/gnn_layers/'+n+'.py'for n in
          ['utils','mesh_edge_block','mesh_graph_mlp','mesh_node_block','graph_types']]
    return dict(packages=z,files={'physicsnemo/'+k:digest((root/k).read_bytes())for k in files})
def inputs(path=None,n=512,m=3072,mode='even'):
    rng=t.Generator().manual_seed(1717)
    if path:
        spec=load(Path(__file__).with_name('mesh.json'))
        with Path(path).open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==spec['sha']
        raw=next(frames(path))
        assert record(0,raw)==spec['sample']
        pos,_,i,j=mesh(raw)
        idx=t.tensor(np.stack([i,j]),dtype=t.long)
        n,m=len(pos),len(i)
        p=t.from_numpy(pos.copy())
        u=t.from_numpy(np.frombuffer(raw['velocity'],'<f4').reshape(600,n,2)[0].copy())
        x=t.cat((u,p,t.ones(n,1)),1)
        diff=p[idx[0]]-p[idx[1]]
        e=t.cat((diff,diff.norm(dim=1,keepdim=True)),1)
    else:
        idx=endpoints(n,m,mode,salt=177)
        x=t.randn(n,5,generator=rng)*.25
        e=t.randn(m,3,generator=rng)*.25
    validate(idx,n,m)
    assert x.isfinite().all()and e.isfinite().all()
    q=t.randn(n,2,generator=rng)*.01
    return x,e,Data(edge_index=idx,num_nodes=n),q
def manual(self,efeat,nfeat,graph):
    head=self.model[0]
    z=project(efeat,nfeat,graph.edge_index,head.weight,head.bias)
    for k,layer in enumerate(self.model):
        if k:z=layer(z)
    return z
def make(kind='plain',segments=0,width=16):
    t.manual_seed(1701)
    m=MeshGraphNet(input_dim_nodes=5,input_dim_edges=3,output_dim=2,mlp_activation_fn='silu',
        hidden_dim_processor=width,hidden_dim_node_encoder=width,hidden_dim_edge_encoder=width,
        hidden_dim_node_decoder=width,processor_size=2,do_concat_trick=kind in ('switch','switch_jit'),
        num_processor_checkpoint_segments=segments)
    if kind=='manual':
        for mod in m.modules():
            if isinstance(mod,MeshGraphEdgeMLPConcat):
                mod.forward=types.MethodType(manual,mod)
    return m
def mapping(key):
    pre,sep,rest=key.partition('.edge_mlp.')
    if not sep:return key,None
    # Map from the stock split model back to an old checkpoint.
    part=['lin_efeat','lin_src','lin_dst']
    if rest in part:return pre+sep+'model.0.weight',part.index(rest)
    if rest=='bias':return pre+sep+'model.0.bias',None
    _,i,field=rest.split('.')
    return pre+sep+'model.'+str(int(i)+1)+'.'+field,None
def sliced(v,pos):
    if pos is None or not v.ndim:return v
    assert v.ndim==2 and v.size(1)==3*v.size(0)
    return v.chunk(3,dim=1)[pos]
def parameters(m,split):
    for name,p in m.named_parameters():
        key,pos=mapping(name) if split else (name,None)
        yield name,p,key,pos
def transfer(m,split,source):
    old=dict(source.named_parameters())
    oldbuffers=dict(source.named_buffers())
    assert oldbuffers.keys()==dict(m.named_buffers()).keys()
    for name,value in m.named_buffers():
        assert value.numel()==oldbuffers[name].numel()==0
    used=set()
    with t.no_grad():
        for name,p,key,pos in parameters(m,split):
            p.copy_(sliced(old[key],pos));used.add(key)
    assert used==old.keys()
    assert max(errors(m,split,old))==0
def errors(m,split,old,field=lambda p:p,atol=3e-5):
    err=[]
    for name,p,key,pos in parameters(m,split):
        v=field(p);ref=sliced(old[key],pos)
        err.extend(compare((v,),(ref,),atol=atol))
    return err
def rollout(fn,x,e,g,count=4):
    hist=[]
    for _ in range(count):
        v=fn(x,e,g)
        x=t.cat((x[:,:2]+v*.05,x[:,2:]),1)
        hist.append(x[:,:2])
    return t.stack(hist)
def learn(m,fn,x,e,g,q):
    m.zero_grad(set_to_none=True)
    a,b=x.detach().requires_grad_(),e.detach().requires_grad_()
    y=fn(a,b,g)
    loss=(y*q).sum()
    loss.backward()
    return (y.detach(),loss.detach(),a.grad,b.grad,*[p.grad for p in m.parameters()])
def describe(m,opt):
    ps=list(m.parameters())
    vs=[v for d in opt.state.values()for v in d.values()if isinstance(v,t.Tensor)]
    p=[v for n,v in m.named_parameters()if '.0.edge_mlp.'in n and ('model.0.weight'in n or 'lin_'in n)]
    return dict(count=len(ps),elements=sum(v.numel()for v in ps),bytes=unique(ps),
        states=len(opt.state),state_bytes=unique(vs),grad_bytes=unique([p.grad for p in ps]),
        first_weight=[[list(v.shape),list(v.stride()),v.storage_offset(),v.untyped_storage().nbytes()] for v in p],
        first_weight_bytes=unique(p),state_keys=list(m.state_dict()))
def optimizer(m):return t.optim.AdamW(m.parameters(),lr=1e-3,eps=1e-5,foreach=False)
def migrate(m,split,opt,old,source):
    original=dict(old.named_parameters())
    assert len(opt.param_groups)==len(source.param_groups)==1
    for name,p,key,pos in parameters(m,split):
        state=source.state[original[key]]
        opt.state[p]={k:sliced(v,pos).clone()for k,v in state.items()}
def states(m,split,opt,old,source):
    weights=dict(old.named_parameters());err={}
    for k in ('step','exp_avg','exp_avg_sq'):
        vals={n:source.state[p][k]for n,p in weights.items()}
        err[k]=max(errors(m,split,vals,lambda p:opt.state[p][k]))
    return err
