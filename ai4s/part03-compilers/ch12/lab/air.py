"""Direct converter only. Keep the CPU run, the converter and device execution distinct."""
from pathlib import Path
import torch as t,sys,hashlib
from torch.fx.experimental.proxy_tensor import make_fx
from importlib import import_module
from fields import mesh,mesh_args,spectrum,spectrum_args,physics,pin_args,check_step,roll,ring_args,store,recap

def trace_cases():
    def pre(x,w,limit):
        y=check_step(x,w)
        return y[1]>limit,y
    programs={
        'implicit':(lambda x,i,j,w:mesh(x,i,j,w),mesh_args()),'explicit':(lambda x,i,j,w:mesh(x,i,j,w,True),mesh_args()),
        'deliver':(lambda x,i,j,w:mesh(x,i,j,w,keep=True),mesh_args()),
        'fft8':(spectrum,spectrum_args()),
        'pin':(t.func.grad_and_value(physics,argnums=1),pin_args()),
        'last':(lambda x,w:roll(x,w),ring_args()),'history':(lambda x,w:roll(x,w,True),ring_args()),
        'predicate':(pre,(*ring_args(),t.tensor(.5)))}
    traced={}
    for key,(fn,args) in programs.items():
        m=make_fx(fn)(*args)
        v=m(*args)
        t.testing.assert_close(fn(*args),v)
        traced[key]=m,args,recap(v)
    return traced
def main(dest):
    t.set_num_threads(1)
    family=trace_cases()
    import torch_npu
    root=Path(torch_npu.__file__).parent/'dynamo'
    sys.path.insert(0,str(root))
    from torchair import npu_fx_compiler as compiler
    from torchair.ge._ge_graph import Data,DataType,GeGraph,default_ge_graph
    from torchair._ge_concrete_graph import fx2ge_converter as convert,ge_apis as ge
    merged=compiler._get_merged_decompositions(compiler.CompilerConfig())
    files={}
    def identify(m):
        f=Path(m.__file__)
        files[str(f.relative_to(root))]=hashlib.sha256(f.read_bytes()).hexdigest()
    identify(compiler);identify(convert)
    def translate(module,params):
        graph=GeGraph()
        seen=[];error=None;env={}
        fx=[str(n.target)for n in module.graph.nodes if n.op=='call_function']
        with default_ge_graph(graph):
            for i,(node,v) in enumerate(zip((n for n in module.graph.nodes if n.op=='placeholder'),params)):
                dtype={t.float32:DataType.DT_FLOAT,t.complex64:DataType.DT_COMPLEX64,t.int64:DataType.DT_INT64}[v.dtype]
                h=Data(index=i,shape=list(v.shape),dtype=dtype,placement='NPU')
                h.set_meta(t.empty_like(v,device='meta'));env[node]=h
            for node in module.graph.nodes:
                if node.op!='call_function':continue
                v=node.meta['val']
                meta=t.empty_strided(v.shape,v.stride(),device='meta',dtype=v.dtype)
                a=t.fx.map_arg(node.args,lambda v:env[v])
                kw=t.fx.map_arg(node.kwargs,lambda v:env[v])
                index=len(graph.op)
                try:
                    identify(import_module('torchair._ge_concrete_graph.ge_converter.aten.'+str(node.target).split('.')[1]))
                    conv=node.target._ge_converter
                    z=conv(*a,**kw,meta_outputs=meta);z.set_meta(meta);env[node]=z
                except Exception as e:
                    error=dict(name=node.name,target=str(node.target),in_table=node.target in merged,
                               reason=type(e).__name__+': '+str(e).splitlines()[0][:180])
                    break
                seen.append(dict(name=node.name,target=str(node.target),begin=index,end=len(graph.op),
                             emitted=[v.type for v in graph.op[index:]],in_table=node.target in merged))
            if error is None:
                result=next(n for n in module.graph.nodes if n.op=='output')
                leaves=t.utils._pytree.tree_leaves(t.fx.map_arg(result.args[0],lambda x:env[x]))
                ge.NetOutput(leaves,dependencies=graph.must_keep_ops)
        return dict(fx=fx,program=module.code,steps=seen,error=error,
                    ge=[dict(name=n.name,op=n.type,inputs=list(n.input))for n in graph.op])
    data={}
    for k,(m,a,o) in family.items():
        result=translate(m,a)
        data[k]=dict(inputs=recap(a),cpu=o,**result)
        print('CASE',k,len(result['fx']),len(result['steps']),len(result['ge']),result['error'],flush=True)
    store(dest,dict(cases=data,files=files,torch=t.__version__,extension=torch_npu.__version__,
        commit=torch_npu.version.git_version))
if __name__=='__main__':main(sys.argv[1])
