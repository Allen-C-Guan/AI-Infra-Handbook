"""Resident GE candidates. Interleave them only after independent validation and compilation."""
from backend import *
def with_sum(x,a,w):return (x@a)@w
def with_reduce(x,a,w):return (x@a)@w

def main(root,dev,wait,seed):
    assert dev!='cpu'
    import torch_npu
    sys.path.insert(0,str(Path(torch_npu.__file__).parent/'dynamo'))
    import torchair as air
    from torchair._ge_concrete_graph.fx2ge_converter import GeConcreteGraph as G
    orig=G.compile;t._dynamo.config.recompile_limit=48
    cpu=[make(frame=j) for j in range(3)];data=[move(q,dev)for q in cpu];gold=[reference(q)for q in cpu]
    options={'auto':all_at_once,'splitL':split_left,'flatL':flat_left,'flatR':flat_right,
             'sum':with_sum,'reduce':with_reduce,'batchL':batch_left}
    resident={};cases={};calls=[]
    def record(obj,*args,**kwargs):
        if not obj._is_compiled:
            calls.append([[i.name,i.type,list(i.input)]for i in obj.graph.op])
        return orig(obj,*args,**kwargs)
    with patch.object(G,'compile',record):
        for k,fn in options.items():
            rule={'sum':repair,'reduce':reduce_flat}.get(k)
            backend=air.get_npu_backend(custom_decompositions={t.ops.aten.matmul_backward.default:rule} if rule else {})
            job=t.compile(fn,backend=backend,fullgraph=True,dynamic=False)
            start=len(calls)
            value,cold=timed(lambda:train(job,data[0]),wait)
            cases[k]=dict(graphs=calls[start:],first=cold,errors=[errors(value,gold[0])])
            del value
            resident[k]=job
            print(k,len(calls)-start,flush=True)
        for k,fn in options.items():resident['eager_'+k]=fn
        for k,fn in resident.items():
            for j in (1,2):
                err=errors(train(fn,data[j]),gold[j])
                cases.setdefault(k,dict(errors=[]))['errors'].append(err)
        before=len(calls)
        # Cost of all three changed inputs, one synchronization at the end of the group.
        def run3(fn):return [train(fn,q)for q in data]
        grouped=timing({k:lambda m=f:run3(m)for k,f in resident.items()},wait,seed,25)
        jobs={k:lambda m=f:train(m,data[0])for k,f in resident.items()}
        single=timing(jobs,wait,seed+1,31)
        for k,fn in jobs.items():cases[k]['peak']=measure_alloc(fn,wait)
        tr=profile({k:v for k,v in jobs.items() if not k.startswith('eager_')},root/'trace',3,seed)
        assert len(calls)==before
    return dict(inputs=[params(q)for q in data],cases=cases,grouped=grouped,single=single,
                submitted=before,extra=len(calls)-before,trace=tr)
if __name__=='__main__':serial(main)
