"""Direct converter tests on the companion wheel; no NPU tasks or data."""
import os,sys,hashlib,json
from pathlib import Path
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
import torch as t
from torch.fx.experimental.proxy_tensor import make_fx
from oracle import wide
import rows
def table():
    names=['rowbook::reduce','aten::segment_reduce','aten::_segment_reduce_backward',
           'aten::repeat_interleave.Tensor','aten::index_add','aten::index_select']
    keys=['CPU','CUDA','PrivateUse1','AutogradPrivateUse1','Meta']
    data={}
    for name in names:
        lines=t._C._dispatch_dump_table(name).splitlines()
        data[name]={k:dict(direct=t._C._dispatch_has_kernel_for_dispatch_key(name,k),
                     effective=next((s for s in lines if s.startswith(k+': ')),None))for k in keys}
    return data

def both(x,ids,base,g):
    y=base.index_add(0,ids,x)
    dx,=t.autograd.grad(y,x,g)
    return y,dx

def main(out):
    t.set_num_threads(1)
    q=wide()
    x=t.tensor(q['x'],dtype=t.float32,requires_grad=True)
    p=t.tensor(q['ptr']);rows.checked(x,p)
    ids=rows.owners(p,len(x));g=t.tensor(q['upstream'],dtype=t.float32)
    args=(x,ids,t.zeros_like(g),g)
    gm=make_fx(both)(*args);y,dx=gm(*args)
    assert ids.tolist()==q['receiver'] and y.tolist()==q['y'] and dx.tolist()==q['dx']
    data=dict(torch=t.__version__,fx=gm.code,before=table())
    import torch_npu as npu
    data.update(npu=npu.__version__,revision=npu.version.git_version,after=table())
    root=Path(npu.__file__).parent/'dynamo';sys.path.insert(0,str(root))
    from torchair.ge._ge_graph import GeGraph,Data,DataType,default_ge_graph
    from torchair._ge_concrete_graph.ge_converter.aten import repeat_interleave,index_add,index_select
    data['files']={mod.__name__.split('.')[-1]:hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()
                   for mod in [repeat_interleave,index_add,index_select]}
    def placeholder(k,z):
        dtype=DataType.DT_INT64 if z.dtype==t.long else DataType.DT_FLOAT
        v=Data(index=k,shape=list(z.shape),dtype=dtype,placement='NPU')
        v.set_meta(t.empty_like(z,device='meta'))
        return v
    data['attributes']={str(k):getattr(k,'_ge_converter',None)is not None for k in
        (t.ops.rowbook.reduce.default,t.ops.aten.segment_reduce.default,t.ops.aten.repeat_interleave.Tensor)}
    g0=GeGraph()
    with default_ge_graph(g0):
        repeat=placeholder(0,p.diff())
        try:t.ops.aten.repeat_interleave.Tensor._ge_converter(repeat,output_size=140,meta_outputs=t.empty_like(ids,device='meta'))
        except Exception as err:data['repeat']=type(err).__name__+': '+str(err).splitlines()[0]
        else:data['repeat']='converted'
    graph=GeGraph();env={};ops=[]
    with default_ge_graph(graph):
        for k,(a,n)in enumerate(zip(args,[v for v in gm.graph.nodes if v.op=='placeholder'])):
            env[n]=placeholder(k,a)
        for node in gm.graph.nodes:
            if node.op!='call_function':continue
            ops.append(str(node.target))
            metadata=node.meta['val']
            val=t.empty_strided(metadata.shape,metadata.stride(),device='meta',dtype=metadata.dtype)
            f=node.target._ge_converter
            a=t.fx.map_arg(node.args,lambda v:env[v]);kw=t.fx.map_arg(node.kwargs,lambda v:env[v])
            b=f(*a,**kw,meta_outputs=val);b.set_meta(val);env[node]=b
    data.update(ops=ops,ge=[dict(name=n.name,kind=n.type,inputs=list(n.input))for n in graph.op])
    with out.open('x')as f:json.dump(data,f,indent=1)
    print(ops,data['repeat'],[w['kind'] for w in data['ge']])
if __name__=='__main__':main(Path(sys.argv[1]))
