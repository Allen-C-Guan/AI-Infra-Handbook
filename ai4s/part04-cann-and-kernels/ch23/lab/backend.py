"""Read-only capture of graphs supplied to TorchAir. Each call is a closed real input case."""
from chain import *
from unittest.mock import patch
import gc

def tensor_meta(x):
    if isinstance(x,t.Tensor):
        return [str(x.dtype),list(map(str,x.shape)),list(map(str,x.stride()))]
    if isinstance(x,(list,tuple)):return [tensor_meta(v)for v in x]
    return str(x)[:80]
def stage(g):
    return [[v.name,v.op,str(v.target)if v.op=='call_function'else v.name,
             [p.name for p in v.all_input_nodes],tensor_meta(v.meta.get('val',v.meta.get('example_value')))]for v in g.graph.nodes]
def measure_alloc(fn,wait):
    wait();t.npu.reset_peak_memory_stats()
    a=t.npu.memory_allocated()
    res=fn();wait()
    hold=t.npu.memory_allocated()-a
    top=t.npu.max_memory_allocated()-a
    del res;wait()
    return [top,hold,t.npu.memory_allocated()-a]
def main(root,dev,wait,seed):
    assert dev!='cpu'
    import torch_npu
    sys.path.insert(0,str(Path(torch_npu.__file__).parent/'dynamo'))
    import torchair as air
    from torchair._ge_concrete_graph.fx2ge_converter import GeConcreteGraph as G
    from torchair.npu_fx_compiler import _NpuFxCompiler as FX
    old=FX.__call__;original=G.compile;parse=G.parse_node
    t._dynamo.config.recompile_limit=48
    files=Path(air.__file__).parent/'_ge_concrete_graph/ge_converter/aten'
    pins={name:sha((files/(name+'.py')).read_bytes())for name in ('matmul','matmul_backward','bmm','mm')}
    cases={};jobs={};pred={}
    cpu=make();q=move(cpu,dev);ref=reference(cpu)
    def put(key,fn,tensors):
        jobs[key]=lambda:train(fn,tensors)
        pred[key]=ref
    for key in ('auto','left','right','flatL','flatR','splitL','batchL','oneL'):
        fn=routes[key];put('eager_'+key,fn,q)
        errors(jobs['eager_'+key](),ref)
    todo=[(k,routes[k],None)for k in ('auto','left','right','flatL','flatR','splitL','batchL','oneL')]
    todo+=[('sum',left,repair),('reduce',left,reduce_flat)]
    for key,op,fix in todo:
        t._dynamo.reset()
        rec=cases[key]=dict(front=[],aot=[],visit=[],ge=[],fix=fix.__name__ if fix else '')
        hits=[]
        def decomp(grad,self,other,mask):
            hits.append([tensor_meta(grad),tensor_meta(self),tensor_meta(other),list(mask)])
            return fix(grad,self,other,mask)
        rules={t.ops.aten.matmul_backward.default:decomp} if fix else {}
        base=air.get_npu_backend(custom_decompositions=rules)
        def send(g,inputs):
            rec['front'].append(stage(g))
            return base(g,inputs)
        def aot(obj,g,inputs):
            rec['aot'].append(stage(g))
            return old(obj,g,inputs)
        def collect(obj,*args,**kwargs):
            if not obj._is_compiled:
                rec['ge'].append([[o.name,o.type,list(o.input)] for o in obj.graph.op])
            return original(obj,*args,**kwargs)
        def visit(obj,target,args,kwargs,meta_outputs):
            start=len(obj.graph.op)
            y=parse(obj,target,args,kwargs,meta_outputs)
            rec['visit'].append([str(target),[o.type for o in obj.graph.op[start:]],tensor_meta(meta_outputs)])
            return y
        fn=t.compile(op,backend=send,fullgraph=True,dynamic=False)
        phase='forward'
        with patch.object(G,'compile',collect),patch.object(G,'parse_node',visit),patch.object(FX,'__call__',aot):
            try:
                a=leaves(q);y,rec['first_forward']=timed(lambda:fn(*a),wait)
                rec['forward_error']=diff(y,ref[0])
                phase='reverse'
                grads,rec['first_reverse']=timed(lambda:t.autograd.grad(loss(y),a),wait)
                rec['error']=errors((y,*grads),ref)
            except Exception as exc:
                if key not in ('left','right','batchL','sum','reduce') or 'NetOutput' not in str(exc):
                    raise
                rec.update(failed=phase,reason=str(exc).split('Traceback')[0][:540],exception=type(exc).__name__)
            rec['hits']=hits
        if 'failed' not in rec:
            # Do not reset Dynamo again while relying on an earlier compiled callable.
            job=lambda:train(fn,q)
            for _ in range(2):errors(job(),ref)
            rec['peak']=measure_alloc(job,wait)
            rec['warm']=timing({key:job},wait,seed,19)
            rec['trace']=profile({key:job},root/('prof-'+key),2,seed)
        print('checked',key,rec.get('failed','pass'),len(hits),len(rec['ge']),flush=True)
        save(root/(key+'.json'),rec)
        del fn;gc.collect()
    baseline=timing(jobs,wait,seed,23)
    traces=profile(jobs,root/'eager',3,seed)
    return dict(cases=cases,inputs=params(q),pins=pins,baseline=baseline,eager=traces)
if __name__=='__main__':serial(main)
