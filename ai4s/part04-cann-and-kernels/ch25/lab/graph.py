"""Training graph inspection on one assigned Ascend device. V2 API excluded by design."""
from ascend import *
from unittest.mock import patch
import gc

def guarded(q,k,v,b,keep):
    empty=~keep.any(-1,keepdim=True)
    safe=t.cat((keep[...,:1]|empty,keep[...,1:]),-1)
    return sdpa(q,k,v,b,safe).masked_fill(empty,0.)

def diagnostic(values,expected):
    rows=[]
    for v,r in zip(values,expected,strict=True):
        x=v.detach().cpu().double();y=r.detach().cpu().double()
        assert x.shape==y.shape
        bad=~t.isfinite(x)
        delta=(x-y).abs().masked_fill(bad,0.)
        rows.append(dict(nonfinite=int(bad.sum()),groups=bad.flatten(1).any(1).nonzero().flatten().tolist(),
                         finite_max=delta.max().item(),wrong=int((delta>.0001).sum())))
    return rows

def shape(v):
    if isinstance(v,t.Tensor):return [str(v.dtype),list(map(str,v.shape)),list(map(str,v.stride()))]
    if isinstance(v,(tuple,list)):return [shape(x)for x in v]
    return str(v)[:50]
def trace(g):
    return [[n.name,n.op,str(n.target) if n.op=='call_function' else n.name,
             [p.name for p in n.all_input_nodes],shape(n.meta.get('val',n.meta.get('example_value')))]for n in g.graph.nodes]

def main(root,dev,wait,seed):
    assert dev!='cpu'
    import torch_npu
    sys.path.insert(0,str(Path(torch_npu.__file__).parent/'dynamo'))
    import torchair as air
    from torchair._ge_concrete_graph.fx2ge_converter import GeConcreteGraph as Graph
    from torchair.npu_fx_compiler import _NpuFxCompiler as FX
    lower=FX.__call__;compile0=Graph.compile
    cases={}
    a=example(96,4,96,96,32,'empty').on(dev,t.float32)
    change=example(96,4,96,96,32,'holes',seed=72).on(dev,t.float32)
    gold=reference(a);shifted=reference(change)
    for name,fn in [('sdpa',sdpa),('guarded',guarded),('explicit',explicit),('stream',stream(32))]:
        t._dynamo.reset()
        backend=air.get_npu_backend()
        rec=cases[name]=dict(front=[],aot=[],ge=[])
        def see(g,inputs):
            rec['front'].append(trace(g))
            return backend(g,inputs)
        def get(obj,g,inputs):
            rec['aot'].append(trace(g))
            return lower(obj,g,inputs)
        def capture(obj,*args,**kw):
            if not obj._is_compiled:
                rec['ge'].append([[r.name,r.type,list(r.input)]for r in obj.graph.op])
            return compile0(obj,*args,**kw)
        compiled=t.compile(fn,backend=see,dynamic=False,fullgraph=True)
        where='forward'
        with patch.object(FX,'__call__',get),patch.object(Graph,'compile',capture):
            xs=[v.detach().requires_grad_()for v in a[:4]]
            try:
                out,rec['start']=timed(lambda:compiled(*xs,a.keep),wait)
                where='reverse'
                grads,rec['back']=timed(lambda:t.autograd.grad(out,xs,a.upstream),wait)
            except Exception as ex:
                rec['failure']=dict(stage=where,kind=type(ex).__name__,detail=str(ex)[:750])
            else:
                rec['outcome']=diagnostic([out,*grads],gold)
                rec['new']=diagnostic(run(compiled,change),shifted)
                rec['same']=diagnostic(run(compiled,a),gold)
                rec['eager']=check(run(fn,a),gold,.0001)
                rec['accepted']=all(not row['nonfinite'] and not row['wrong']
                          for k in ('outcome','same','new')for row in rec[k])
        print('phase',name,len(rec['ge']),rec.get('failure','ok'),flush=True)
        if 'failure' not in rec:
            rec['events']=profile(dict(compiled=train(compiled,a)),root/('trace-'+name),2,seed)
            print('numeric',name,rec['accepted'],rec['outcome'],flush=True)
        if rec.get('accepted'):
            jobs=dict(compiled=train(compiled,a),eager=train(fn,a),native_repair=train(restored(32),a))
            for job in jobs.values():check(job(),gold,.0001)
            rec['times']=timing(jobs,wait,seed,19)
            rec['memory']=memory(jobs,wait)
            del jobs
        save(root/(name+'.json'),rec)
        del compiled;gc.collect()
    return dict(inputs=a.describe(),cases=cases)
if __name__=='__main__':serial(main)
