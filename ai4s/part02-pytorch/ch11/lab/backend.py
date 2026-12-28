"""Metadata only, on the Ascend-enabled author installation. No device allocation or execution."""
from pathlib import Path
import torch as t
from torch.fx.experimental.proxy_tensor import make_fx
from oracle import write,start,trajectory,transpose
import sys,hashlib,os

def main(dest):
    t.set_num_threads(1)
    import torch_npu as npu
    root=Path(npu.__file__).parent/'dynamo'
    sys.path.insert(0,str(root))
    from torchair import npu_fx_compiler as comp
    from torchair.ge._ge_graph import Data,DataType,GeGraph,default_ge_graph
    from torchair._ge_concrete_graph.ge_converter.aten import roll,sub,add,mul,cat,index_select
    from importlib import import_module
    slice_mod=import_module('torchair._ge_concrete_graph.ge_converter.aten.slice')
    modules=[roll,sub,mul,add,index_select,slice_mod,cat,comp]
    files={Path(m.__file__).name:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()for m in modules}
    table=comp._get_merged_decompositions(comp.CompilerConfig())
    extra=t.ops.aten.roll.default
    data=dict(torch=t.__version__,npu=npu.__version__,files=files,roll_in_table=extra in table,
        direct={name:hasattr(getattr(t.ops.higher_order,name),'_ge_converter')for name in ['scan','while_loop']})
    def convert(gm,args):
        graph=GeGraph()
        env={};seen=[];problem=None
        with default_ge_graph(graph):
            for k,(node,z)in enumerate(zip((w for w in gm.graph.nodes if w.op=='placeholder'),args)):
                dt=DataType.DT_INT64 if z.dtype==t.long else DataType.DT_FLOAT
                h=Data(index=k,shape=list(z.shape),dtype=dt,placement='NPU')
                h.set_meta(t.empty_like(z,device='meta'))
                env[node]=h
            for node in gm.graph.nodes:
                if node.op!='call_function':continue
                seen.append(str(node.target))
                m=node.meta['val']
                meta=t.empty_strided(m.shape,m.stride(),device='meta',dtype=m.dtype)
                a=t.fx.map_arg(node.args,lambda v:env[v])
                kw=t.fx.map_arg(node.kwargs,lambda v:env[v])
                try:
                    ans=node.target._ge_converter(*a,**kw,meta_outputs=meta)
                    ans.set_meta(meta);env[node]=ans
                except Exception as e:
                    problem=type(e).__name__+': '+str(e).splitlines()[0][:200]
                    break
        return dict(fx=gm.code,seen=seen,error=problem,ge=[dict(op=z.type,name=z.name,inputs=list(z.input))for z in graph.op])
    for mode in ('native','merged','split','gather'):
        def fn(x,a,*extra):
            if mode=='gather':shift=x.index_select(0,extra[0])
            elif mode=='split':shift=t.cat([x[-1:],x[:-1]],0)
            else:shift=t.roll(x,1,0)
            return x+a*(shift-x)
        x=t.tensor(start(),requires_grad=True)
        a=t.tensor(.25,requires_grad=True)
        idx=[t.tensor([3,0,1,2])] if mode=='gather' else []
        gm=make_fx(fn,decomposition_table=table if mode=='merged' else None)(x,a,*idx)
        y=gm(x,a,*idx);z=gm(y,a,*idx)
        dx,da=t.autograd.grad(z[2],(x,a))
        assert z.tolist()==trajectory(start(),[.25,.25])[-1]
        assert dx.tolist()==transpose(start(),[.25,.25])['adjoint'][0] and da.item()==2.
        e=convert(gm,[x,a,*idx])
        data[mode]=dict(**e,step=y.tolist(),end=z.tolist(),dx=dx.tolist(),da=da.item())
        print(mode,e['error'],e['seen'],[n['op']for n in e['ge']])
    write(dest,data)
if __name__=='__main__':main(sys.argv[1])
