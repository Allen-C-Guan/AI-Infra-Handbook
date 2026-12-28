"""Process-local experiment limited to this signed, single-axis, fixed FP32 ring."""
from ge import *
from tasks import extract
import random,statistics,time
def gather(x,a,left):
    for _ in range(16):
        x=x+a*(x.index_select(1,left)-x)
    return x
def gather_loss(x,a,left):return gather(x,a,left).square().sum()
def run(root,skip):
    root=root.resolve();root.mkdir()
    air,ext=initialize()
    from torchair._ge_concrete_graph import fx2ge_converter as cv, ge_apis as ops
    from torchair._ge_concrete_graph.ge_converter.aten import roll
    from torchair._ge_concrete_graph.fx2ge_converter import GeConcreteGraph as G
    target=t.ops.aten.roll.default
    original=target._ge_converter
    calls=[]
    def restricted(self,shifts,dims=None,meta_outputs=None):
        if (self.dtype!=ops.DataType.DT_FLOAT or list(self.symsize)!=[8,64]or
            dims not in ([-1],[1])or len(shifts)!=1 or type(shifts[0])!=int or shifts[0] not in (1,-1,63)):
            raise ValueError('outside the teaching case')
        calls.append([list(shifts),list(dims)])
        return ops.Roll(self,shifts=[shifts[0]%64],dims=[1])
    z=dict(calls=calls,cases={},ext=ext.__version__,device=t.npu.get_device_name(0))
    functions=dict(slices=by_slices,gather=gather,slices_grad=split_loss,gather_grad=gather_loss)
    if not skip:functions.update(roll=ring,roll_grad=objective)
    jobs={}
    def case(k):
        fn,args,train=jobs[k]
        val=fn(*args)
        if train:
            dx,da=t.autograd.grad(val,args[:2])
            return dict(loss=val,dx=dx,da=da)
        return dict(final=val)
    def verify(k,v):
        return inspect({tag:r.detach().cpu().numpy()for tag,r in v.items()},ref,False)
    ref=evolve(*seed())
    wait=t.npu.synchronize
    def probe(self,*a,**kw):
        if not self._is_compiled:
            r['stages'].append([op.type for op in self.graph.op])
        return compile_fn(self,*a,**kw)
    compile_fn=G.compile
    try:
        if not skip:cv.register_fx_node_ge_converter(target)(restricted)
        with patch.object(G,'compile',probe):
            for k,fn in functions.items():
                train=k.endswith('_grad')
                inputs=setup('ring','npu:0',train)[0]
                if k.startswith('gather'):
                    left=(np.arange(64)-1)%64
                    assert np.array_equal(np.sort(left),np.arange(64)) and left[0]==63
                    inputs=(*inputs,t.from_numpy(left).to('npu:0'))
                jobs[k]=(t.compile(fn,backend=air.get_npu_backend(),fullgraph=True,dynamic=False),inputs,train)
                r=z['cases'][k]=dict(stages=[])
                try:y=case(k);wait()
                except Exception as e:
                    r['failure']=failure(e);del jobs[k]
                    print('FAILED',k,r['failure']['text'][:235],flush=True)
                else:
                    r['answer']=verify(k,y);del y
                    print('PASS',k,[len(v)for v in r['stages']],flush=True)
        for k in jobs:
            y=case(k);wait();verify(k,y);del y
        pr=ext.profiler
        with pr.profile(activities=[pr.ProfilerActivity.CPU,pr.ProfilerActivity.NPU],record_shapes=True,
                    on_trace_ready=pr.tensorboard_trace_handler(str(root/'trace'))):
            for k in jobs:
                with t.profiler.record_function('ch16/'+k):
                    v=case(k);wait()
                del v
        z.update(extract(root/'trace'))
        rng=random.Random(int(sys.argv[2]));names=list(jobs);us={k:[]for k in names}
        z['orders']=[]
        for rep in range(-5,41):
            rng.shuffle(names)
            if rep>=0:z['orders'].append(names.copy())
            for k in names:
                start=time.perf_counter_ns()
                value=case(k);wait()
                dt=(time.perf_counter_ns()-start)/1000.
                verify(k,value);del value
                if rep>=0:us[k].append(dt)
        z['us']=us
        for k in names:
            print('COST',k,statistics.median(us[k]),sum(x['case']==k for x in z['tasks']),flush=True)
    finally:target._ge_converter=original
    dump(root/'result.json',z)
if __name__=='__main__':run(Path(sys.argv[1]),'--skip' in sys.argv)
