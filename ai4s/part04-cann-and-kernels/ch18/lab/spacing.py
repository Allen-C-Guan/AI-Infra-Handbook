"""Keep the output and the 32-byte phase of every row start fixed, vary source placement."""
from workload import *
from tiles import initialise
from window import windows
def indices(m):
    if m<=0 or m%8:raise ValueError
    e=np.arange(m,dtype='int64')
    rng=np.random.default_rng(1837)
    p=e.copy()
    for j in range(8):p[j::8]=rng.permutation(e[j::8])
    return dict(near=e,spaced=m+17*e,random=18*m+17*p)
def make(m):
    ids=indices(m)
    assert all(np.array_equal(q%8,ids['near']%8)for q in ids.values())
    assert len(np.unique(np.concatenate(list(ids.values()))))==3*m
    return {k:t.from_numpy(v)for k,v in ids.items()}
def run(root,seed):
    t.set_num_threads(1)
    ext=initialise()
    wait=t.npu.synchronize
    root=root.resolve();root.mkdir()
    m=131072;f=37
    host=make(m)
    ids={k:v.npu() for k,v in host.items()}
    expected=t.stack([t.arange(m,dtype=t.float32)+j*.125 for j in range(f)],1)
    payload=expected.npu()
    # A single table. No allocation/initialization included in the timing window.
    x=t.full((35*m,f),-99.,device='npu')
    for k,i in ids.items():x.index_copy_(0,i,payload)
    assert x.data_ptr()%32==0
    def call(k):return x.index_select(0,ids[k])
    def check(k,reps):
        wait()
        a=time.perf_counter_ns()
        for _ in range(reps):v=call(k)
        b=time.perf_counter_ns();wait();c=time.perf_counter_ns()
        assert t.equal(v.cpu(),expected)
        return [(b-a)/1000,(c-a)/1000]
    keys=list(ids);rng=random.Random(seed);rng.shuffle(keys)
    batch=32
    z=dict(expected=describe(expected),idx={k:describe(v)for k,v in host.items()},rows=len(x),
       stride=list(x.stride()),seed=seed,device=t.npu.get_device_name(0),bytes=x.numel()*4,
       first={k:check(k,1)for k in keys},batch=batch,samples={k:[]for k in keys},orders=[],groups={})
    for it in range(-5,41):
        rng.shuffle(keys)
        if it>=0:z['orders'].append(keys.copy())
        for k in keys:
            dt=check(k,batch)
            if it>=0:z['samples'][k].append(dt)
    print('HOT',[(k,statistics.median(a[1]for a in v)/batch)for k,v in z['samples'].items()],flush=True)
    pr=ext.profiler
    for name in ('PipeUtilization','L2Cache','Memory'):
        cfg=pr._ExperimentalConfig(profiler_level=pr.ProfilerLevel.Level1,aic_metrics=getattr(pr.AiCMetrics,name))
        dest=root/name
        with pr.profile(activities=[pr.ProfilerActivity.CPU,pr.ProfilerActivity.NPU],experimental_config=cfg,record_shapes=True,
                      on_trace_ready=pr.tensorboard_trace_handler(str(dest))):
            for it in range(13):
                rng.shuffle(keys)
                for k in keys:
                    with t.profiler.record_function('addr18/'+k):
                        v=call(k);wait()
                    del v
        r=z['groups'][name]=windows(dest,'addr18/')
        print('SPACING',name,[(k,statistics.median(float(a['Duration(us)'])for a in r['tasks']if a['case']==k))for k in keys],flush=True)
        assert len(r['tasks'])==39
    save(root/'result.json',z)
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
