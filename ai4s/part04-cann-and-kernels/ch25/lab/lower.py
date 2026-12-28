"""Retain the restricted custom backward, change only the value reduction used in its forward."""
from graph import *
def main(root,dev,wait,seed):
    assert dev!='cpu'
    import torch_npu
    sys.path.insert(0,str(Path(torch_npu.__file__).parent/'dynamo'))
    import torchair as air
    from torchair._ge_concrete_graph.fx2ge_converter import GeConcreteGraph as Graph
    from torchair.npu_fx_compiler import _NpuFxCompiler as FX
    hits=[];aot=[];ge=[]
    def value(x,dim=(),keepdim=False):
        assert len(dim)==1 and dim[0]in (-1,x.ndim-1) and keepdim
        hits.append([list(x.shape),list(dim)])
        return x.max(dim[0],keepdim=True).values
    raw=FX.__call__;compile0=Graph.compile
    def rec(obj,fx,inputs):
        aot.append(trace(fx))
        return raw(obj,fx,inputs)
    def capture(obj,*args,**kw):
        if not obj._is_compiled:ge.append([[u.name,u.type,list(u.input)]for u in obj.graph.op])
        return compile0(obj,*args,**kw)
    data=[example(96,4,96,96,32,k,seed=i+25).on(dev,t.float32)for i,k in enumerate(('empty','late','holes'))]
    base=stream(32)
    ready=t.compile(base,backend=air.get_npu_backend(custom_decompositions={t.ops.aten.amax.default:value}),
                    fullgraph=True,dynamic=False)
    results={}
    with patch.object(Graph,'compile',capture),patch.object(FX,'__call__',rec):
        for i,a in enumerate(data):
            gold=reference(a)
            y,cold=timed(train(ready,a),wait)
            results[i]=dict(errors=check(y,gold,.0001),times=cold)
    assert hits and len(aot)==2
    a=data[0];gold=reference(a)
    jobs=dict(ready=train(ready,a),stream=train(base,a),sdpa=train(sdpa,a),repair=train(restored(32),a))
    for job in jobs.values():check(job(),gold,.0001)
    times=timing(jobs,wait,seed,21)
    print('reduction',hits,times['median'],flush=True)
    return dict(results=results,hits=hits,aot=aot,ge=ge,times=times,memory=memory(jobs,wait),
                events=profile(dict(ready=jobs['ready']),root/'trace',2,seed))
if __name__=='__main__':serial(main)
