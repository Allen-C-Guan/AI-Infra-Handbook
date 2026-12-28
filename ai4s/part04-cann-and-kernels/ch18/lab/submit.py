"""Control for allocation versus dispatch. One reusable output; consumers finish before reuse."""
from workload import *
from tiles import initialise
from window import windows
from measure import timing
def run(root,seed,probe):
    ext=initialise();pr=ext.profiler
    wait=t.npu.synchronize
    root=root.resolve();root.mkdir()
    stream=t.npu.Stream()
    cases={}
    for tag in (['tiny']if probe else ['tiny','base','f32','f64','large']):
        host=problem(tag);expected=gold(host)[0]
        x,i,j,w=[v.npu() for v in host[:4]]
        aux=t.empty(len(i),x.shape[1],device='npu');temp=t.empty_like(aux);y=t.empty_like(x)
        wait()
        def reused():
            t.index_select(x,0,i,out=aux)
            t.mul(aux,w,out=temp)
            y.zero_()
            return y.index_add_(0,j,temp)
        def eager():return aggregate(x,i,j,w)
        with t.npu.stream(stream):
            for _ in range(4):eager();reused()
        wait()
        g=t.npu.NPUGraph()
        tic=time.perf_counter_ns()
        with t.npu.graph(g,stream=stream):
            reused()
        wait()
        def replay():
            g.replay()
            return y
        got=replay();wait()
        startup=(time.perf_counter_ns()-tic)/1000
        compare(got,(expected,))
        private=got.clone()
        x.neg_();flipped=replay();wait();compare(flipped,(-expected,))
        compare(got,(-expected,));compare(private,(expected,))
        x.neg_();wait()
        tasks=dict(eager=eager,reuse=reused,replay=replay,owned=lambda:replay().clone())
        r=cases[tag]=dict(capture_first_us=startup,original=describe(private),after=describe(got),shared=got.data_ptr()==flipped.data_ptr(),times={})
        for n in (1,8):
            def call(fn):
                for _ in range(n):v=fn()
                return v
            jobs={k:lambda f=v:call(f)for k,v in tasks.items()}
            z=r['times'][str(n)]=timing(jobs,wait,lambda k,v:compare(v,(expected,)),seed+n,3 if probe else 41)
            print('LAUNCH',tag,n,[(k,round(z['median'][k]/n,2))for k in tasks],flush=True)
        if tag in ('tiny','base'):
            folder=root/tag
            with pr.profile(activities=[pr.ProfilerActivity.CPU,pr.ProfilerActivity.NPU],record_shapes=True,
                     on_trace_ready=pr.tensorboard_trace_handler(str(folder))):
                for _ in range(4):
                    for k,f in tasks.items():
                        with t.profiler.record_function('submit18/'+k):v=f();wait()
            r['profile']=windows(folder,'submit18/')
            print('LAUNCHED',tag,len(r['profile']['tasks']),[v['Type']for v in r['profile']['tasks'][:13]],flush=True)
        save(root/(tag+'.json'),r)
        del got,private,flipped,aux,temp,y,x,i,j,w,g
    save(root/'result.json',dict(device=t.npu.get_device_name(0),seed=seed,cases=cases))
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]),'--probe'in sys.argv)
