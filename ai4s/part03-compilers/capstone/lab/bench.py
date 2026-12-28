"""Compile the *same* pair program three ways. Separate profiling, first calls and hot timings."""
from transform import *
from contextlib import nullcontext
from unittest.mock import patch
POLICIES=('pairs','rows','grid')
CASES=[(8,128,24),(8,128,256),(8,128,1024),(32,2048,32),(32,2048,512),
       (32,2048,4096),(32,2048,32768),(32,2048,32768,'repeat')]
def study(root,seed,npu=False,probe=False):
    root=root.resolve();root.mkdir()
    z=dict(seed=seed,torch=t.__version__,rev=t.version.git_version,npu=npu,cases={})
    if npu:
        import ascend
        air,ext=ascend.initialize()
        from torchair._ge_concrete_graph.fx2ge_converter import GeConcreteGraph as G
        dev='npu:0';wait=t.npu.synchronize;get=air.get_npu_backend
        z.update(extension=ext.__version__,device=t.npu.get_device_name(0),hf32=t.npu.matmul.allow_hf32,
            files={})
        from torchair._ge_concrete_graph.ge_converter.aten import index_select,index_add,mm,tanh
        for module in (index_select,index_add,mm,tanh):
            z['files'][module.__name__]=digest(Path(module.__file__).read_bytes())
        original=G.compile
    else:
        import native
        bind();dev='cpu';wait=lambda:None;get=lambda:native.lookup_backend('inductor')
        os.environ['TORCHINDUCTOR_CACHE_DIR']=str(root/'cache')
        z.update(machine=os.uname().machine,threads=t.get_num_threads())
    groups=[1]if probe else [1,3,6]if npu else list(range(len(CASES)))
    groups+=[-1]if probe else [-1,-6]
    for code in groups:
        t._dynamo.reset()
        train=code<0
        case=CASES[abs(code)]
        detail=abs(code)==1
        tag=('grad_'if train else 'infer_')+'_'.join(map(str,case))
        info,cpu,g,target=shape_case(*case)
        args=ready(cpu,train,dev);grad=g.to(dev)if train else None
        gold=target if train else target[:1]
        r=z['cases'][tag]=dict(inputs=info,training=train,paths={})
        jobs={}
        for key in POLICIES:
            q=r['paths'][key]=dict(graphs=[],errors=[],submitted=[])
            fn=make(q['graphs'],key,get(),detail,validated=True)
            jobs[key]=lambda f=fn:evaluate(f,args,grad)
            if not train:
                op=globals()[key]
                r['paths']['eager_'+key]=dict(errors=[])
                jobs['eager_'+key]=lambda f=op:(f(*args),)
        def check(k,v):
            p=r['paths'][k];err=compare(v,gold)
            if not p['errors']:
                p['errors']=err;p['results']=[brief(i)for i in v]
            else:p['errors']=[max(a,b)for a,b in zip(p['errors'],err,strict=True)]
        def log(obj,*a,**kw):
            if not obj._is_compiled:
                q['submitted'].append([[op.name,op.type,list(op.input)]for op in obj.graph.op])
            return original(obj,*a,**kw)
        # Initial invocation order is shuffled. Compilation hooks are removed for the timing rounds.
        order=list(jobs);random.Random(seed+code).shuffle(order)
        for k in order:
            q=r['paths'][k];dest=root/tag/k
            ctx=patch.object(G,'compile',log)if npu else native.patch(dest) if detail else nullcontext()
            with ctx:
                wait();a=time.perf_counter_ns()
                tmp=jobs[k]();wait();q['first_ms']=(time.perf_counter_ns()-a)/1e6
            check(k,tmp);del tmp
            if k in POLICIES:
                assert len(q['graphs'])==1 and q['graphs'][0]['decision']==('original'if k=='pairs'else k)
                if not npu and detail:q['programs']=native.evidence(dest)
        r['first_order']=order
        r['timing']=time_jobs(jobs,wait,check,seed+code,3 if probe else 41)
        for k,f in jobs.items():
            v,mem=ascend.peak(f)if npu else native.profile(f,k)
            check(k,v);del v
            r['paths'][k]['memory']=mem
        if npu and detail:
            pr=ext.profiler
            folder=root/tag/'profile'
            with pr.profile(activities=[pr.ProfilerActivity.CPU,pr.ProfilerActivity.NPU],record_shapes=True,
                            on_trace_ready=pr.tensorboard_trace_handler(str(folder))):
                for k,f in jobs.items():
                    with t.profiler.record_function('p03/'+k):
                        out=f();wait()
                    del out
            r['trace']=ascend.extract(folder)
        for k in POLICIES:
            p=r['paths'][k];assert len(p['graphs'])==1
            if npu:assert len(p['submitted'])==1+int(train)
            elif detail:assert len(p['programs'])==1+int(train)
        print('JOIN',tag,info['distinct'],{k:round(r['timing']['median'][k],2)for k in jobs},
            [(p['memory']['peak'],[len(g)for g in p.get('submitted',[])])for p in r['paths'].values()],flush=True)
        save(root/(tag+'.json'),r)
    save(root/'result.json',z)
if __name__=='__main__':study(Path(sys.argv[1]),int(sys.argv[2]),'--npu'in sys.argv,'--probe'in sys.argv)
