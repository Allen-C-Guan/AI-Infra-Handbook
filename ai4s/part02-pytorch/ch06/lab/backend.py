"""Author probe. Load the extension explicitly. No NPU tensors or device execution."""
import os,sys,hashlib,ctypes,json
from pathlib import Path
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
import torch
from torch.fx.experimental.proxy_tensor import make_fx
from request import batch

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table():
    names=['index_add','index_add_','index_add.out','index_select','segment_reduce','copy_']
    keys=['CPU','CUDA','PrivateUse1','AutogradPrivateUse1','Autograd',
          'CompositeExplicitAutogradNonFunctional','CompositeExplicitAutograd','ADInplaceOrView']
    d={}
    for name in names:
        op='aten::'+name
        base,_,over=op.partition('.')
        lines=torch._C._dispatch_dump_table(op).splitlines()
        d[name]=dict(schema=str(torch._C._dispatch_find_schema_or_throw(base,over).schema()),
                     direct={k:torch._C._dispatch_has_kernel_for_dispatch_key(op,k)for k in keys},
                     rows={k:next((line.split(': ',1)[1]for line in lines if line.startswith(k+': ')),None)
                           for k in keys+['AutogradCPU','Functionalize']})
    return d

def main(out):
    record=dict(torch=torch.__version__,rev=torch.version.git_version,before=table())
    import torch_npu as npu
    record.update(npu=npu.__version__,revision=npu.version.git_version,after=table())
    kit=Path(os.environ['ASCEND_TOOLKIT_HOME'])
    header=kit/'include/aclnnop/aclnn_index_add.h'
    lib=kit/'lib64/libopapi.so'
    handle=ctypes.CDLL(str(lib))
    record['sdk']=dict(kit=kit.name,header=digest(header),library=digest(lib),
        symbols={k:hasattr(handle,k)for k in ('aclnnIndexAdd','aclnnIndexAddGetWorkspaceSize')})
    sys.path.insert(0,str(Path(npu.__file__).parent/'dynamo'))
    from torchair.ge._ge_graph import GeGraph,default_ge_graph,Data,DataType
    from torchair._ge_concrete_graph.ge_converter.aten import index_add
    record['converter']=digest(Path(index_add.__file__))
    def build(itype,direction,op='default'):
        x,i,s=batch();i=i.to(itype)
        if op=='default':fn=lambda x,i,s:x.index_add(direction,i,s)
        elif op=='out':fn=lambda x,i,s,t:torch.index_add(x,direction,i,s,out=t)
        else:fn=lambda x,i,s:x.index_add_(direction,i,s)
        ins=[x,i,s]+([torch.empty_like(x)]if op=='out'else [])
        gm=make_fx(fn)(*[v.clone()for v in ins])
        node,=[n for n in gm.graph.nodes if n.op=='call_function']
        ans=dict(target=str(node.target),sizes=[list(v.shape) for v in ins],dim=direction,
                 stride=[list(v.stride())for v in ins],fx=gm.code)
        converter=getattr(node.target,'_ge_converter',None)
        if converter is None:
            ans['outcome']='no converter attribute'
            return ans
        g=GeGraph()
        with default_ge_graph(g):
            lookup={}
            for k,(fx,t)in enumerate(zip([n for n in gm.graph.nodes if n.op=='placeholder'],ins)):
                dt={torch.int64:DataType.DT_INT64,torch.int32:DataType.DT_INT32,torch.float32:DataType.DT_FLOAT}[t.dtype]
                v=Data(index=k,dtype=dt,shape=list(t.shape),placement='NPU')
                v.set_meta(torch.empty_like(t,device='meta'))
                lookup[fx]=v
            args=torch.fx.map_arg(node.args,lambda n:lookup[n])
            kw=torch.fx.map_arg(node.kwargs,lambda n:lookup[n])
            try:converter(*args,**kw,meta_outputs=torch.empty_like(x,device='meta'))
            except (RuntimeError,NotImplementedError) as err:
                ans['outcome']=str(err).splitlines()[0]
                return ans
        ans.update(outcome='lowered',ge=[dict(name=v.name,op=v.type,inputs=list(v.input),
            attrs={k:str(a).strip()for k,a in v.attr.items() if k in ('axis','dst_type')}) for v in g.op])
        return ans
    record['routes']={k:build(t,d,v)for k,t,d,v in [
        ('long',torch.long,0,'default'),('int',torch.int32,0,'default'),
        ('negative',torch.long,-2,'default'),('out',torch.long,0,'out'),('write',torch.long,0,'write')]}
    with out.open('x')as f:json.dump(record,f,indent=1)
    print(record['sdk'])
    for k,v in record['routes'].items():print(k,v['target'],v['outcome'],len(v.get('ge',[])))
if __name__=='__main__':main(Path(sys.argv[1]))
