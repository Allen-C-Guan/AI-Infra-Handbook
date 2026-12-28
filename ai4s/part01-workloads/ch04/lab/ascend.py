"""Capture direct registration, effective table entries, and single-op GE lowering. No NPU data."""
import os,sys,json,hashlib,importlib.util
from pathlib import Path
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
import torch
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
ops=['aten::index_add','aten::index_add_','aten::index_add.out','aten::segment_reduce','aten::_segment_reduce_backward']
def registrations():
    result={}
    for op in ops:
        n,_,over=op.partition('.')
        ds={k:torch._C._dispatch_has_kernel_for_dispatch_key(op,k)for k in
            ['CPU','CUDA','PrivateUse1','Autograd','CompositeExplicitAutogradNonFunctional']}
        result[op]=dict(schema=str(torch._C._dispatch_find_schema_or_throw(n,over).schema()),direct=ds,
                      entry=[s for s in torch._C._dispatch_dump_table(op).splitlines()if s.startswith(('PrivateUse1:','AutogradPrivateUse1:'))])
    return result
def run():
    out=dict(torch=torch.__version__,rev=torch.version.git_version,pre=registrations())
    if not importlib.util.find_spec('torch_npu'):return out
    import torch_npu as npu
    out.update(npu=npu.__version__,npu_rev=npu.version.git_version,post=registrations())
    ac=os.getenv('ASCEND_TOOLKIT_HOME')
    if ac:
        f=Path(ac)/'include/aclnnop/aclnn_index_add.h'
        if f.exists():out['header']=dict(kit=Path(ac).name,file=f.name,sha256=digest(f),signatures=[s for s in f.read_text().splitlines()if s.startswith('ACLNN_API')])
    if str(npu.__version__)!='2.10.0.post7':return out
    root=Path(npu.__file__).parent/'dynamo'
    sys.path.insert(0,str(root))
    from torchair.ge._ge_graph import GeGraph,default_ge_graph,Data,DataType
    from torchair._ge_concrete_graph.ge_converter.aten import index_add
    out['bundle']={f.name:digest(f)for f in [Path(index_add.__file__),root/'torchair/npu_fx_compiler.py'] if f.exists()}
    def ge(itype,dim,with_out=False):
        n=GeGraph()
        kind=DataType.DT_INT64 if itype==torch.int64 else DataType.DT_INT32
        with default_ge_graph(n):
            vs=[]
            for no,(sz,typ,dt)in enumerate([([4,2],DataType.DT_FLOAT,torch.float32),([5],kind,itype),([5,2],DataType.DT_FLOAT,torch.float32)]):
                u=Data(index=no,dtype=typ,shape=sz,placement='NPU')
                u.set_meta(torch.empty(sz,dtype=dt,device='meta'));vs.append(u)
            data,idx,src=vs
            meta=torch.empty((4,2),dtype=torch.float32,device='meta')
            if with_out:
                target=Data(index=3,dtype=DataType.DT_FLOAT,shape=[4,2],placement='NPU')
                target.set_meta(meta)
                torch.ops.aten.index_add.out._ge_converter(data,dim,idx,src,out=target,meta_outputs=meta)
            else:
                torch.ops.aten.index_add.default._ge_converter(data,dim,idx,src,meta_outputs=meta)
        return [dict(name=v.name,op=v.type,inputs=list(v.input),
                     attrs={k:str(a).strip()for k,a in v.attr.items() if k in ('axis','dst_type')})
                for v in n.op]
    out['ge64']=ge(torch.int64,0)
    out['ge32']=ge(torch.int32,0)
    out['negative_dim']=ge(torch.int64,-2)
    try:ge(torch.int64,0,True)
    except RuntimeError as e:out['error']=str(e)
    else:out['error']=None
    return out

if __name__=='__main__':
    d=run()
    with Path(sys.argv[1]).open('x')as f:json.dump(d,f,indent=2,ensure_ascii=False)
    for k,v in d.get('post',d['pre']).items():print(k,v['direct']['PrivateUse1'],v['entry'][:1])
    print(d.get('bundle'),[v['op']for v in d.get('ge64',[])],d.get('error'))
