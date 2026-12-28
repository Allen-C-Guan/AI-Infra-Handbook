"""Replace one decomposition in a private backend. No global patch of framework semantics."""
from graph import *

def defined_softmax(x,dim,dtype=None):
    # Exact scope: finite scores interspersed with negative infinity.
    missing=~(x > -t.inf).any(dim,keepdim=True)
    clean=x.masked_fill(missing,0.)
    if dtype is not None:clean=clean.to(dtype)
    return t.ops.aten._softmax.default(clean,dim,False).masked_fill(missing,0.)

def primitive(x):return t.ops.aten._safe_softmax.default(x,-1)
def one(fn,x):
    a=x.detach().requires_grad_()
    ans=fn(a)
    g=t.arange(x.size(-1),dtype=x.dtype,device=x.device).expand_as(ans).contiguous()
    return ans.detach(),t.autograd.grad(ans,a,g)[0]

def main(root,dev,wait,seed):
    import torch_npu
    assert dev!='cpu'
    sys.path.insert(0,str(Path(torch_npu.__file__).parent/'dynamo'))
    import torchair as air
    from torchair._ge_concrete_graph.fx2ge_converter import GeConcreteGraph as Graph
    from torchair.npu_fx_compiler import _NpuFxCompiler as FX
    converter=Path(air.__file__).parent/'_ge_concrete_graph/ge_converter/aten/_softmax.py'
    actual=sha(converter.read_bytes())
    s=t.tensor([[0.,0.,0.,0.],[-t.inf]*4,[0.,-t.inf,math.log(3.),-t.inf]],dtype=t.float32)
    x=s.to(dev);other=s.clone();other[1,2]=0.
    a=example(3,2,64,64,32,'empty',seed=32).on(dev,t.float32)
    g=a.keep.clone();g[2,0,0,2]=True;with_one=a._replace(keep=g)
    raw=FX.__call__;compile0=Graph.compile
    trials={}
    for label,base,patch_rule in [('single',primitive,False),('replace',primitive,True),('layer',sdpa,False),('repair',sdpa,True)]:
        t._dynamo.reset()
        capture=trials[label]=dict(aot=[],ge=[],hits=[])
        def rec(obj,fx,inputs):
            capture['aot'].append(trace(fx))
            return raw(obj,fx,inputs)
        def ge(obj,*args,**kw):
            if not obj._is_compiled:capture['ge'].append([[u.name,u.type,list(u.input)]for u in obj.graph.op])
            return compile0(obj,*args,**kw)
        def rule(x,dim,dtype=None):
            capture['hits'].append([list(x.shape),dim,str(dtype)])
            return defined_softmax(x,dim,dtype)
        choices={t.ops.aten._safe_softmax.default:rule}if patch_rule else {}
        fn=t.compile(base,backend=air.get_npu_backend(custom_decompositions=choices),fullgraph=True,dynamic=False)
        with patch.object(Graph,'compile',ge),patch.object(FX,'__call__',rec):
            for k,z in enumerate(['empty','one','replay']):
                if base==primitive:
                    q=other.to(dev)if k==1 else x
                    u=one(fn,q);target=one(primitive,q.cpu().double())
                    eager=one(primitive,q)
                    if patch_rule:
                        check(one(lambda y:defined_softmax(y,-1),q),target)
                else:
                    data=with_one if k==1 else a
                    u=run(fn,data);target=reference(data);eager=run(sdpa,data)
                check(eager,target)
                capture[z]=diagnostic(u,target)
                if k==0 and base==primitive:
                    capture['finite_rows']=[v[[0,2]].cpu().tolist()for v in target]
                if patch_rule:check(u,target)
        if patch_rule:assert capture['hits']
        print('isolated',label,len(capture['hits']),[d['nonfinite']for d in capture['empty']],flush=True)
        save(root/(label+'.json'),capture)
        del fn;gc.collect()
    return dict(cases=trials,converter_sha=actual)
if __name__=='__main__':serial(main)
