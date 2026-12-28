"""One policy per fresh process. Measure complete, synchronous requests and record every order."""
from specimen import *
import statistics,random,time
from torch._dynamo import utils
def now():return time.perf_counter_ns()
def metrics():
    return [dict(duration_us=m.duration_us,inductor_us=m.inductor_cumulative_compile_time_us,
                 reason=getattr(m,'fail_type',None))for m in utils.get_compilation_metrics()]
def trial(root,mode,seed,device,long,policy='seven'):
    t.set_num_threads(1);t.set_num_interop_threads(1)
    if device:
        from device import setup
        air,ext=setup()
        backend=air.get_npu_backend()
        wait=t.npu.synchronize
    else:
        os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
        backend='inductor'
        def wait():pass
    data=inputs(root,100 if policy!='seven' else 7)
    gold=[reference(x)[0]for x in data]
    if device:data=[tuple(z.to('npu:0')for z in row)for row in data]
    prepare(mode,data)
    packed=[pack(*x)for x in data]if mode=='bucket'else [None]*len(data)
    rid=list(range(len(data)))
    if policy=='sorted':rid.sort(key=lambda k:(len(data[k][0]),len(data[k][1])))
    if policy=='clustered':rid=[i for i in rid for _ in range(3)]
    if policy=='cycle':rid*=3
    if policy=='sorted':rid=[i for i in rid for _ in range(3)]
    wait()
    utils.clear_compilation_metrics()
    start=now()
    op=work if mode=='eager'else make(mode,backend,full=policy=='seven')
    init=(now()-start)/1e3
    z=dict(mode=mode,seed=seed,policy=policy,cpu=sorted(os.sched_getaffinity(0)) if not device else None,
           machine=t.npu.get_device_name(0) if device else os.uname().machine,
           init_us=init,first=[],rounds=[],blocks=[],source=load(root/'source.json')['source'])
    def timed(k,ready):
        x=data[k];pre=packed[k]if ready else None
        tick=now();y=call(op,mode,x,pre);wait();us=(now()-tick)/1e3
        error=compatible(y.cpu(),gold[k])
        return [k,us,error]
    for k in rid:
        m=len(metrics())
        v=timed(k,False)
        z['first'].append(v+[metrics()[m:]])
    if policy=='seven':
        rng=random.Random(seed)
        for iteration in range(-5,41):
            keys=rid.copy()
            rng.shuffle(keys)
            schedule=[(k,False)for k in keys]
            if mode=='bucket':
                schedule=[]
                for k in keys:
                    pair=[(k,False),(k,True)]
                    if (k+iteration+seed)%2:pair.reverse()
                    schedule+=pair
            out=[timed(k,paid)+[paid]for k,paid in schedule]
            if iteration>=0:z['rounds'].append(out)
        if not device and long:
            # Exactly seven requests per cycle, accumulated by blocks. Validate after every block.
            for _ in range(long):
                tick=now()
                for cycle in range(500):
                    for k in rid:y=call(op,mode,data[k])
                us=(now()-tick)/1e3
                compatible(y,gold[rid[-1]])
                z['blocks'].append([len(rid)*500,us])
    z['metrics']=metrics()
    return z
def main(root,target,mode,seed,device,long,policy):
    target=target.resolve()
    os.environ['TORCHINDUCTOR_CACHE_DIR']=str(target.with_suffix('.cache'))
    r=trial(root,mode,seed,device,long,policy)
    dump(target,r)
    print('CASE',mode,r['machine'],policy,len(r['metrics']),round(sum(x[1]for x in r['first'])/1000,3),
        statistics.median(x[1]for row in r['rounds']for x in row if not x[3])if r['rounds']else None,
        round(sum(x[1]for x in r['blocks'])/1000,3),flush=True)
if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]),sys.argv[5]=='npu',int(sys.argv[6]),sys.argv[7])
