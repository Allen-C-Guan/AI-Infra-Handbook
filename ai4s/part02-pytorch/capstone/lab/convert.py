"""Replay a forward-only request and a two-step training FX program through direct converters.
No NPU execution. CPU values are checked before converting the metadata.
"""
from pathlib import Path
import sys,hashlib,json
from importlib import import_module
import torch as t
from torch.fx.experimental.proxy_tensor import make_fx
from case import ids,score,setup,manual

def scalar(z,a,idx):return z.new_zeros((4,1)).index_add(0,idx,z*a).square().sum()/2
def force(z,a,idx):return -t.func.grad(scalar)(z,a,idx)
def prepare():
    q=setup().detach().float()
    a=t.tensor(1.,dtype=t.float32)
    def both(z,p,idx):return score(z,p,idx,1/3)
    plans={'energy':(scalar,(q,a,ids)),'force':(force,(q,a,ids)),
        'train':(t.func.grad_and_value(both,argnums=(0,1)),(q,t.ones(2),ids))}
    plans['explicit']=(t.func.grad_and_value(lambda z,p,i:manual(z,p,i,1/3),argnums=(0,1)),(q,t.ones(2),ids))
    ret={}
    for key,(fn,args) in plans.items():
        fx=make_fx(fn)(*args)
        out=fx(*args)
        if key=='energy':assert out.item()==4
        elif key=='force':assert out.flatten().tolist()==[-2,-2,-2]
        else:
            (x,p),y=out
            t.testing.assert_close(p,t.full_like(p,-4/9))
            t.testing.assert_close(x.flatten(),t.tensor([0.,5/9,-4/9]))
            t.testing.assert_close(y,y.new_tensor(19/9))
        ret[key]=fx,args
    return ret
def main(output):
    data=dict(torch=t.__version__)
    programs=prepare()
    import torch_npu
    data['torch_npu']=torch_npu.__version__
    sys.path.insert(0,str(Path(torch_npu.__file__).parent/'dynamo'))
    from torchair.ge._ge_graph import Data,DataType,GeGraph,default_ge_graph
    hashes={}
    for key,(fx,args) in programs.items():
        graph=GeGraph();env={};record=[];error=None
        with default_ge_graph(graph):
            for i,(node,arg) in enumerate(zip((n for n in fx.graph.nodes if n.op=='placeholder'),args)):
                dt=DataType.DT_INT64 if arg.dtype==t.long else DataType.DT_FLOAT
                symbol=Data(index=i,shape=list(arg.shape),dtype=dt,placement='NPU')
                symbol.set_meta(t.empty_like(arg,device='meta'));env[node]=symbol
            for node in fx.graph.nodes:
                if node.op!='call_function':continue
                val=node.meta['val']
                meta=t.empty_strided(val.shape,val.stride(),device='meta',dtype=val.dtype)
                args=t.fx.map_arg(node.args,lambda n:env[n])
                kw=t.fx.map_arg(node.kwargs,lambda n:env[n])
                path=str(node.target).split('.')[1]
                module=import_module('torchair._ge_concrete_graph.ge_converter.aten.'+path)
                hashes[path]=hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
                size=len(graph.op)
                try:
                    x=node.target._ge_converter(*args,**kw,meta_outputs=meta)
                    x.set_meta(meta)
                    env[node]=x
                except Exception as e:
                    error=[node.name,type(e).__name__,str(e).splitlines()[0][:220]]
                    break
                record.append([node.name,str(node.target),[v.type for v in graph.op[size:]]])
        data[key]=dict(code=fx.code,steps=record,error=error,
             ge=[[v.name,v.type,list(v.input)]for v in graph.op],
             count=sum(x.op=='call_function'for x in fx.graph.nodes))
        print(key,len(record),data[key]['count'],len(graph.op),error,flush=True)
    data['files']=hashes
    with output.open('x')as f:json.dump(data,f,indent=1)
if __name__=='__main__':main(Path(sys.argv[1]))
