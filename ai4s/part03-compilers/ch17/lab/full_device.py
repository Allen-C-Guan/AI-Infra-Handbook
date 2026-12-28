"""Run an actual PhysicsNeMo model on one assigned NPU. No CPU graph replay."""
from model import *
from device import initialize,submit,peak,patch
from rewrite import getitem,Node,one,snapshot
from complete import parameters_flat
from series import measure
def select_pairs(gm):
    # Closed model, already range checked. Require all four canonical reads at two layers.
    graph=gm.graph
    pairs=[]
    for old in graph.nodes:
        if not one(old,getitem)or len(old.args)!=2:continue
        x,row=old.args
        if not one(row,getitem):continue
        idx,k=row.args
        if type(k)is not int or k not in (0,1)or not isinstance(idx,Node):continue
        if idx.op!='call_method'or idx.target!='long'or idx.args[0].op!='placeholder':continue
        pairs.append((old,x,row,idx,k))
    if len(pairs)!=4 or [p[4]for p in pairs]!=[0,1,0,1] or len({p[3].args[0]for p in pairs})!=1:
        raise ValueError('not this closed model')
    for old,x,row,idx,k in pairs:
        with graph.inserting_before(old):
            v=graph.call_function(t.index_select,(x,0,row))
        old.replace_all_uses_with(v);graph.erase_node(old)
    graph.lint();gm.recompile()
def work(root,seed,probe):
    root=root.resolve();root.mkdir()
    air,ext=initialize()
    from torchair._ge_concrete_graph.fx2ge_converter import GeConcreteGraph as G
    orig=G.compile;parse=G.parse_node
    t._dynamo.config.recompile_limit=32
    z=version();z.update(device=t.npu.get_device_name(0),npu=ext.__version__,hf32=t.npu.matmul.allow_hf32,phases={})
    ref=make();data=inputs()
    x,e,g,q=data
    cpu=learn(ref,ref,*data)
    gradients=parameters_flat(ref,'plain',cpu[4:])
    with t.no_grad():end=rollout(ref,x,e,g)
    x,e,g,q=x.npu(),e.npu(),g.clone().to('npu:0'),q.npu()
    for train in ([True] if probe else [False,True]):
        t._dynamo.reset()
        phase='training' if train else 'inference'
        r=z['phases'][phase]=dict(cases={})
        jobs={}
        def verify(k,v):
            if train:
                extra=parameters_flat(jobs[k][1],k,v[4:])
                return compare(v[:4],cpu[:4],atol=3e-4)+compare([extra[n]for n in gradients],list(gradients.values()),atol=3e-4)
            return compare(list(v),list(end),atol=1e-4)
        def prepare(k,info):
            m=make(k);transfer(m,k=='switch_jit',ref);m.train(train)
            m.to('npu:0')
            import torch._decomp as dec
            table=dec.get_decompositions([t.ops.aten.silu_backward.default])if train and k!='unmodified'else {}
            info['extra']=[str(key)for key in table]
            delegate=air.get_npu_backend(custom_decompositions=table)
            def sink(gm,examples):
                if k.startswith('select_'):
                    select_pairs(gm)
                    info['sent']=snapshot(gm)
                return delegate(gm,examples)
            fn=t.compile(m,fullgraph=True,dynamic=False,backend=backend(info['graphs'],k.endswith('fx'),sink))
            def job():
                if train:return learn(m,fn,x,e,g,q)
                with t.no_grad():return rollout(fn,x,e,g)
            return job,m
        for k in (['base','select_fx']if probe else (['unmodified']if train else [])+['base','fx','switch_jit','select_base','select_fx']):
            info=r['cases'][k]=dict(graphs=[],visits=[],stages=[])
            run,m=jobs[k]=prepare(k,info)
            def collect(obj,*a,**kw):
                if not obj._is_compiled:info['stages'].append(submit(obj))
                return orig(obj,*a,**kw)
            def visit(obj,target,args,kwargs,meta_outputs):
                info['visits'].append(str(target))
                return parse(obj,target,args,kwargs,meta_outputs)
            a=time.perf_counter_ns()
            with patch.object(G,'compile',collect),patch.object(G,'parse_node',visit):
                try:v=run();t.npu.synchronize()
                except Exception as err:
                    info['failure']=[type(err).__name__,str(err)[:600]]
                    print('FAIL',phase,k,info['failure'],flush=True)
                    jobs.pop(k);continue
            info['first_ms']=(time.perf_counter_ns()-a)*1e-6
            info['error']=verify(k,v);del v
            m.zero_grad(set_to_none=True);v,info['alloc']=peak(run);verify(k,v);del v
            print('REAL',phase,k,max(info['error']),[v['rewritten']for v in info['graphs']],
                  [len(a)for a in info['stages']],info['alloc'],flush=True)
        if jobs:
            r['timing']=measure({k:v[0]for k,v in jobs.items()},t.npu.synchronize,verify,seed+int(train),reps=3 if probe else 31)
        save(root/(phase+'.json'),r)
    save(root/'result.json',z)
if __name__=='__main__':work(Path(sys.argv[1]),int(sys.argv[2]),'--probe'in sys.argv)
