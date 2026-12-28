"""Separate eager, AOT eager, raw GE and a private lowering to ordinary GE operators."""
from trials import *
from unittest.mock import patch
import gc

def trace(g):
    return [[n.name,n.op,str(n.target) if n.op=='call_function'else n.name,[v.name for v in n.all_input_nodes]]
            for n in g.graph.nodes]
def main(root,dev,wait,seed):
    assert dev!='cpu'
    meta=load_bridge(sys.argv[3])
    import torch_npu
    sys.path.insert(0,str(Path(torch_npu.__file__).parent/'dynamo'))
    import torchair as air
    from torchair._ge_concrete_graph.fx2ge_converter import GeConcreteGraph as G
    from torchair.npu_fx_compiler import _NpuFxCompiler as FX
    old=FX.__call__;original=G.compile
    first,gold=fill(dev,'skew',1,0)
    other,change=fill(dev,'skew',1,2)
    p=Plan(boundaries('skew'),4,5,True)
    direct=wrap(p);native_op=native(first)['index']
    cases={}
    for k in ['aot','native','mapping','raw']:
        t._dynamo.reset()
        result=cases[k]=dict(front=[],aot=[],ge=[],hit=[])
        def indices(x,ptr):
            assert tuple(ptr)==p.ptr and x.shape[0] in (E,N)
            return t.cat([x.new_full((b-a,),i,dtype=t.int64)for i,(a,b)in
                          enumerate(zip(ptr,ptr[1:]))if b>a])
        def decompose(x,ptr,mode,cut,rotate,teams):
            result['hit'].append('reduce')
            ids=indices(x,ptr)
            return t.index_add(x.new_zeros(8,37),0,ids,x)
        def grad(g,ptr,teams):
            result['hit'].append('pull')
            ids=indices(g,ptr)
            return t.index_select(g,0,ids)
        decompositions={push:decompose,pull:grad}if k=='mapping'else{}
        fn=native_op if k=='native'else direct
        if k=='aot':backend=t._dynamo.lookup_backend('aot_eager')
        else:backend=air.get_npu_backend(custom_decompositions=decompositions)
        def send(g,inputs):
            result['front'].append(trace(g))
            return backend(g,inputs)
        def aot(obj,g,inputs):
            result['aot'].append(trace(g))
            return old(obj,g,inputs)
        def collect(obj,*a,**kw):
            if not obj._is_compiled:
                result['ge'].append([[o.name,o.type,list(o.input)]for o in obj.graph.op])
            return original(obj,*a,**kw)
        op=t.compile(fn,backend=send,fullgraph=True,dynamic=False)
        phase='forward'
        with patch.object(G,'compile',collect),patch.object(FX,'__call__',aot):
            x=first[0].detach().requires_grad_()
            try:
                y,result['first']=timed(lambda:op(x),wait)
                phase='reverse'
                dx,result['second']=timed(lambda:t.autograd.grad(y,x,first[2])[0],wait)
            except Exception as e:
                if k!='raw':raise
                result.update(failure=phase,error=type(e).__name__,reason=str(e).split('Original traceback:')[0][:530])
            else:
                verify((y,dx),gold)
                result.update(outputs=[digest(y),digest(dx)])
        if 'failure'not in result:
            jobs0=jobs(dict(compiled=op,eager=fn),other)['train']
            for job in jobs0.values():verify(job(),change)
            result['new']=[digest(v)for v in jobs0['compiled']()]
            result['clock']=timing(jobs0,wait,seed,19)
            result['events']=profile(jobs0,root/(k+'-trace'),2,seed)
        print('route',k,result.get('failure','ok'),result.get('reason',''),result['hit'],flush=True)
        save(root/(k+'.json'),result)
        del op;gc.collect()
    return dict(library=meta,cases=cases)
if __name__=='__main__':serial(main)
