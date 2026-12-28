"""Registration and direct per-node TorchAir inspection. No calls with NPU data."""
import os,sys,json,hashlib
from pathlib import Path
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
import torch as t
from torch.fx.experimental.proxy_tensor import make_fx
from handoff import gather,writable,ByRow,contract
from edges import join,prepare
def tables():
    names=['index_select','mul.Tensor','expand','scatter_add','scatter_add_','segment_reduce',
           '_sparse_addmm','_sparse_mm','sparse_sampled_addmm','_to_sparse_csr','_to_dense']
    keys=['PrivateUse1','SparsePrivateUse1','SparseCsrPrivateUse1']
    out={}
    for name in names:
        op='aten::'+name
        lines=t._C._dispatch_dump_table(op).splitlines()
        out[name]={key:dict(direct=t._C._dispatch_has_kernel_for_dispatch_key(op,key),
            item=next((v for v in lines if v.startswith(key+': ')),None))for key in keys}
    return out
def main(out):
    x,i,j,w,base=contract(join('B'))
    p=prepare(i,j.flatten(),3,5)
    args=(x,i,j,w,base)
    row=(x,i[p.perm],w,p.perm,t.bincount(j.flatten(),minlength=5))
    requests=[('gather',gather,args),('write',writable,args),
        ('functional',t.func.functionalize(writable),args),('rows',ByRow(),row)]
    graphs={name:(make_fx(fn)(*z),z)for name,fn,z in requests}
    for gm,z in graphs.values():assert t.equal(gm(*z),gather(*args))
    info=dict(torch=t.__version__,before=tables())
    import torch_npu as npu
    info.update(npu=npu.__version__,revision=npu.version.git_version,after=tables())
    root=Path(npu.__file__).parent/'dynamo'
    sys.path.insert(0,str(root))
    from torchair.ge._ge_graph import GeGraph,Data,DataType,default_ge_graph
    import torchair._ge_concrete_graph.ge_converter.aten.index_select
    base_dir=root/'torchair/_ge_concrete_graph/ge_converter/aten'
    info['files']={op:hashlib.sha256((base_dir/(op+'.py')).read_bytes()).hexdigest()for op in
                   ['index_select','scatter_add','scatter_add_','expand','mul','clone']}
    def convert(gm,args):
        graph=GeGraph();env={};events=[]
        with default_ge_graph(graph):
            for k,(v,u)in enumerate(zip(args,[n for n in gm.graph.nodes if n.op=='placeholder'])):
                dt={t.float32:DataType.DT_FLOAT,t.long:DataType.DT_INT64}[v.dtype]
                a=Data(index=k,dtype=dt,shape=list(v.shape),placement='NPU')
                a.set_meta(t.empty_like(v,device='meta'));env[u]=a
            for n in gm.graph.nodes:
                if n.op!='call_function':continue
                target=n.target;step=dict(op=str(target));events.append(step)
                f=getattr(target,'_ge_converter',None)
                if not f:step['error']='no direct converter attribute';break
                a=t.fx.map_arg(n.args,lambda v:env[v]);b=t.fx.map_arg(n.kwargs,lambda v:env[v])
                meta=n.meta['val']
                val=t.empty_strided(meta.shape,meta.stride(),dtype=meta.dtype,device='meta')
                try:r=f(*a,**b,meta_outputs=val);r.set_meta(val)
                except Exception as err:
                    step['error']=type(err).__name__+': '+str(err).splitlines()[0]
                    break
                step.update(shape=list(meta.shape),stride=list(meta.stride()));env[n]=r
        return dict(steps=events,ge=[dict(op=q.type,name=q.name,inputs=list(q.input))for q in graph.op])
    data={k:convert(gm,args)for k,(gm,args) in graphs.items()}
    with out.open('x')as f:json.dump(dict(**info,graphs=data),f,indent=1)
    for k,r in data.items():print(k,r['steps'][-1],[q['op']for q in r['ge']])
if __name__=='__main__':main(Path(sys.argv[1]))
