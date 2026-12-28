"""CPU double derivative, then the corresponding single-node-at-a-time GE graph with metadata."""
import os,sys,json,hashlib
from pathlib import Path
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
import torch as t
from torch.fx.experimental.proxy_tensor import make_fx
def twice(x,g,h):
    y=t.tanh(x)
    d=t.ops.aten.tanh_backward.default(g,y)
    return t.autograd.grad(d,x,h)[0]

def trace():
    x=t.linspace(-1,1,37*24).reshape(37,24).requires_grad_()
    g=t.ones_like(x)*.5;h=t.ones_like(x)*.25
    gm=make_fx(twice)(x,g,h)
    y=t.tanh(x)
    want=-2*y*(1-y.square())*g*h
    t.testing.assert_close(gm(x,g,h),want)
    return gm, [x,g,h]

def main(out):
    gm,args=trace()
    calls=[n for n in gm.graph.nodes if n.op=='call_function']
    names=sorted({n.target._schema.name+('.'+n.target._schema.overload_name if n.target._schema.overload_name else '')for n in calls})
    def registrations():
        return {name:dict(direct=t._C._dispatch_has_kernel_for_dispatch_key(name,'PrivateUse1'),
                       table=[r for r in t._C._dispatch_dump_table(name).splitlines()if r.startswith('PrivateUse1:')])for name in names}
    info=dict(torch=t.__version__,fx=gm.code,before=registrations())
    import torch_npu as npu
    info.update(npu=npu.__version__,revision=npu.version.git_version,after=registrations())
    sys.path.insert(0,str(Path(npu.__file__).parent/'dynamo'))
    from torchair.ge._ge_graph import GeGraph,default_ge_graph,Data,DataType
    from torchair._ge_concrete_graph.ge_converter.aten import tanh,tanh_backward
    def digest(m):return hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
    info['files']={m.__name__.split('.')[-1]:digest(m) for m in (tanh,tanh_backward)}
    def convert():
        graph=GeGraph()
        env={};steps=[]
        with default_ge_graph(graph):
            for k,(a,n)in enumerate(zip(args,[v for v in gm.graph.nodes if v.op=='placeholder'])):
                u=Data(index=k,dtype=DataType.DT_FLOAT,shape=list(a.shape),placement='NPU')
                u.set_meta(t.empty_like(a,device='meta'));env[n]=u
            for n in calls:
                fn=getattr(n.target,'_ge_converter',None)
                meta=n.meta['val']
                fake=t.empty(meta.shape,dtype=meta.dtype,device='meta')
                step=dict(op=str(n.target),shape=list(meta.shape));steps.append(step)
                if fn is None:step['error']='no direct attribute';break
                try:
                    a=t.fx.map_arg(n.args,lambda v:env[v]);kw=t.fx.map_arg(n.kwargs,lambda v:env[v])
                    r=fn(*a,**kw,meta_outputs=fake);r.set_meta(fake)
                    env[n]=r
                    step['success']=True
                except Exception as err:
                    step['error']=type(err).__name__+': '+str(err).splitlines()[0]
                    break
        return dict(steps=steps,nodes=[dict(name=v.name,kind=v.type,inputs=list(v.input))for v in graph.op])
    info['raw']=convert()
    gold=gm(*args)
    gm.graph.eliminate_dead_code()
    gm.graph.lint();gm.recompile()
    t.testing.assert_close(gm(*args),gold)
    calls=[n for n in gm.graph.nodes if n.op=='call_function']
    info.update(clean=convert(),after_dce=gm.code)
    with out.open('x')as f:json.dump(info,f,indent=1)
    print(info['fx'],[v['kind']for v in info['clean']['nodes']])
if __name__=='__main__':main(Path(sys.argv[1]))
