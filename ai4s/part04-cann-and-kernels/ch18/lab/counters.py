"""Four *separate* PMU collections. Host windows include a final synchronization."""
from workload import *
from window import windows
from tiles import initialise
groups=['PipeUtilization','MemoryUB','Memory','L2Cache']
SIZES=['tiny','base','permuted','hot','f32','f40','f64','large','large_permuted']
def one(root,seed,probe):
    ext=initialise()
    pr=ext.profiler
    root=root.resolve();root.mkdir()
    jobs={};info={}
    wait=t.npu.synchronize
    for tag in (['base','hot']if probe else SIZES):
        data=problem(tag);ref=gold(data)
        info[tag]=contract(data,ref)
        js=prepare(data,'npu:0')
        audit(js,data,ref,wait)
        def run(v=js):
            return v['graph'](),v['matrix']()
        jobs[tag]=run
        for _ in range(3):
            y,b=run();wait()
            compare((y,b),(ref[0],ref[3]))
        del data,ref,y,b
    z=dict(about=dict(device=t.npu.get_device_name(0),torch=t.__version__,ext=ext.__version__,hf32=t.npu.matmul.allow_hf32),
           seed=seed,inputs=info,groups={})
    for idx,name in enumerate(groups):
        dest=root/name
        cfg=pr._ExperimentalConfig(profiler_level=pr.ProfilerLevel.Level1,aic_metrics=getattr(pr.AiCMetrics,name))
        calls=[];names=list(jobs);rng=random.Random(seed+idx)
        with pr.profile(activities=[pr.ProfilerActivity.CPU,pr.ProfilerActivity.NPU],experimental_config=cfg,record_shapes=True,
                      on_trace_ready=pr.tensorboard_trace_handler(str(dest))):
            for rep in range(3 if probe else 9):
                rng.shuffle(names)
                for tag in names:
                    with t.profiler.record_function('probe18/'+tag):
                        y=jobs[tag]();wait()
                    calls.append(tag);del y
        r=z['groups'][name]=windows(dest,'probe18/')
        assert calls==[v[2]for v in r['spans']]
        stats={}
        for i,tag in enumerate(calls):
            kinds=[u['Type'] for u in r['tasks'] if u['window']==i]
            stats[tag]=kinds
            assert kinds,(name,i,tag)
        print('GROUP',name,len(calls),len(r['tasks']),stats,flush=True)
        save(root/(name+'.json'),r)
    save(root/'result.json',z)
if __name__=='__main__':one(Path(sys.argv[1]),int(sys.argv[2]),'--probe'in sys.argv)
