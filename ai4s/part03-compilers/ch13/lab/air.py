"""Probe converter units on the matching Ascend installation, not a device benchmark."""
import sys,hashlib
from pathlib import Path
from importlib import import_module
import torch as t
from torch.fx.experimental.proxy_tensor import make_fx
from sample import write,batch,validate_shape,oracle
from capture import flat,canon
from routes import reduce_rows,select,custom,validity,conditional,pack,bucket
from front import compact
def cases():
    x,i,p=batch()
    oracle(x,i,p)
    raw=[('max_only',lambda i:i.max(),(i,)),('scalar',lambda i:i.max().item()+1,(i,)),
        ('test',lambda i,p:i.max()>=p.size(0)-1,(i,p)),('fixed',reduce_rows,(x,i,p)),
        ('predicate',validity,(i,p)),('cond',conditional,(x,i,p)),('where',select,(x,i,p)),
        ('bucket',bucket,pack(x,i,p,4,4)),('custom',custom,(x,i,p)),('compact',compact,(x,i,p))]
    for key,fn,args in raw:
        m=make_fx(fn,tracing_mode='symbolic' if key=='scalar'else 'real')( *args)
        v=m(*args)
        t.testing.assert_close(fn(*args),v)
        yield key,m,args,flat(v)
def main(out):
    t.set_num_threads(1)
    programs=list(cases())
    import torch_npu
    root=Path(torch_npu.__file__).parent/'dynamo'
    sys.path.insert(0,str(root))
    from torchair import npu_fx_compiler as compiler
    from torchair.ge._ge_graph import Data,DataType,GeGraph,default_ge_graph
    from torchair._ge_concrete_graph import fx2ge_converter as conv,ge_apis as ge
    files={}
    def stamp(mod):
        path=Path(mod.__file__)
        files[str(path.relative_to(root))]=hashlib.sha256(path.read_bytes()).hexdigest()
    stamp(compiler);stamp(conv)
    merged=compiler._get_merged_decompositions(compiler.CompilerConfig())
    def translate(m,args):
        g=GeGraph();env={};events=[];error=None
        with default_ge_graph(g):
            for k,(node,x)in enumerate(zip((n for n in m.graph.nodes if n.op=='placeholder'),args)):
                dtype={t.int64:DataType.DT_INT64,t.float32:DataType.DT_FLOAT}[x.dtype]
                y=Data(index=k,shape=list(x.shape),dtype=dtype,placement='NPU')
                y.set_meta(t.empty_like(x,device='meta'));env[node]=y
            for node in m.graph.nodes:
                if node.op!='call_function':continue
                op=node.target;count=len(g.op)
                try:
                    if str(op).startswith('aten.'):
                        mod=import_module('torchair._ge_concrete_graph.ge_converter.aten.'+str(op).split('.')[1])
                        stamp(mod)
                    if not hasattr(op,'_ge_converter'):
                        raise LookupError('no direct converter attribute at this entry')
                    vals=t.fx.map_arg(node.args,lambda n:env[n])
                    kw=t.fx.map_arg(node.kwargs,lambda n:env[n])
                    val=node.meta.get('val')
                    meta=t.empty_strided(val.shape,val.stride(),dtype=val.dtype,device='meta')if isinstance(val,t.Tensor)else None
                    y=op._ge_converter(*vals,**kw,meta_outputs=meta)
                    if meta is not None:y.set_meta(meta)
                    env[node]=y
                except Exception as e:
                    error=dict(node=node.name,target=str(op),type=type(e).__name__,reason=canon(e).splitlines()[0],
                        in_table=op in merged)
                    break
                events.append([str(op),[n.type for n in g.op[count:]]])
            if not error:
                outputs=next(v for v in m.graph.nodes if v.op=='output')
                syms=t.utils._pytree.tree_leaves(t.fx.map_arg(outputs.args[0],lambda n:env[n]))
                ge.NetOutput(syms,dependencies=g.must_keep_ops)
        return dict(program=canon(m.code),steps=events,error=error,ge=[[n.name,n.type,list(n.input)]for n in g.op])
    results={}
    for k,m,args,v in programs:
        r=translate(m,args)
        results[k]=dict(cpu=v,**r)
        print('PROBE',k,len(r['steps']),len(r['ge']),r['error'],flush=True)
    write(out,dict(torch=t.__version__,npu=torch_npu.__version__,revision=torch_npu.version.git_version,
                     files=files,results=results))
if __name__=='__main__':main(Path(sys.argv[1]))
