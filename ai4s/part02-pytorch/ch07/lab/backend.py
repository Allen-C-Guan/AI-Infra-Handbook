"""Probe registered overloads and convert a tiny FX operator into a GE expression.
No tensors on the NPU. Uses version-specific private APIs. Run with autoload disabled."""
import os,sys,json,hashlib,importlib.util
from pathlib import Path
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
import torch as t
def table():
    out={}
    for n in ('aten::tanh','aten::tanh_backward','aten::tanh_backward.grad_input','aten::mul.Tensor'):
        out[n]=dict(direct={k:t._C._dispatch_has_kernel_for_dispatch_key(n,k) for k in ('CPU','CUDA','PrivateUse1','Autograd')},
                    entries=[s for s in t._C._dispatch_dump_table(n).splitlines()if s.startswith(('PrivateUse1:', 'AutogradPrivateUse1:', 'CPU:','AutogradCPU:'))])
    return out
def static():
    d=dict(torch=t.__version__,revision=t.version.git_version,pre=table())
    base=Path(os.getenv('ASCEND_TOOLKIT_HOME','/usr/local/Ascend/cann-9.2.1'))
    f=base/'include/aclnnop/aclnn_tanh_backward.h'
    if f.exists():d['header']=dict(name=f.name,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),aclnn=[line for line in f.read_text().splitlines()if 'ACLNN_API' in line])
    if not importlib.util.find_spec("torch_npu"):return d
    import torch_npu
    d.update(npu=torch_npu.__version__,npu_rev=torch_npu.version.git_version,post=table())
    if str(d['npu'])!='2.10.0.post7':return d
    ta=Path(torch_npu.__file__).parent/'dynamo'
    sys.path.insert(0,str(ta))
    from torchair.ge._ge_graph import GeGraph,default_ge_graph,Data,DataType
    from torchair._ge_concrete_graph.ge_converter.aten import tanh_backward as conv
    f=Path(conv.__file__);d['converter']=dict(file=f.name,sha=hashlib.sha256(f.read_bytes()).hexdigest())
    graph=GeGraph()
    with default_ge_graph(graph):
        a=[]
        for i in range(2):
            v=Data(index=i,dtype=DataType.DT_FLOAT,shape=[32,768],placement='NPU')
            v.set_meta(t.empty((32,768),dtype=t.float32,device='meta'))
            a.append(v)
        meta=t.empty((32,768),dtype=t.float32,device='meta')
        fn=t.ops.aten.tanh_backward
        fn.default._ge_converter(*a,meta_outputs=meta)
        try:fn.grad_input._ge_converter(*a,grad_input=a[0],meta_outputs=meta)
        except RuntimeError as e:
            assert 'not supported' in str(e)
            d['out_error']=str(e)
        else:raise AssertionError("Version-specific converter expectation changed")
    d['ge']=[(node.name,node.type,list(node.input)) for node in graph.op]
    assert d['ge'][-1][1]=='TanhGrad'
    return d
if __name__=='__main__':
    out=static()
    f=Path(sys.argv[1]);f.parent.mkdir(exist_ok=True,parents=True)
    f.write_text(json.dumps(out,indent=2))
    print('wrote',f)
