"""Compute-ready latency, not a framework ranking. No profiler in timed paths."""
import sys,os,random,time,statistics,platform
from pathlib import Path
from oracle import write,trajectory
# Restrict affinity before importing XLA. Each run has a new, empty cache.
def measure(dest,seed):
    cpus=sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{cpus[0]})
    os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD='0',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',TORCHINDUCTOR_COMPILE_THREADS='1',
        TORCHINDUCTOR_CACHE_DIR=str(dest.parent.resolve()/('inductor-'+dest.stem)))
    import numpy as np
    from eager import t,loop
    from jaxring import jax,j,form
    t.set_num_threads(1)
    t.set_num_interop_threads(1)
    def timer(fn,unit=1e6):
        t0=time.perf_counter_ns()
        z=fn()
        return z,(time.perf_counter_ns()-t0)/unit
    n=16;b=16;m=64
    values=[[(i*11+j*3)%17-8 for j in range(m)]for i in range(b)]
    ref=[trajectory(x,[.25]*n)[-1]for x in values]
    data=np.array(values,dtype=np.float64)
    tx=t.from_numpy(data.copy());ta=tx.new_tensor(.25)
    (jx,ja),place=timer(lambda:jax.block_until_ready((j.array(data),j.array(.25,dtype=j.float64))))
    def make(n):return lambda x,a:loop(x,a,n)
    full=t.compile(make(n),fullgraph=True,dynamic=False,backend='inductor')
    part=t.compile(make(4),fullgraph=True,dynamic=False,backend='inductor')
    def blocks():
        z=tx
        for _ in range(4):z=part(z,ta)
        return z
    jobs={'eager':lambda:loop(tx,ta,n),'full':lambda:full(tx,ta),'blocks':blocks}
    order=['unroll','scan']
    rng=random.Random(seed);rng.shuffle(order)
    prepare={}
    for k in order:
        raw=form(n,'python' if k=='unroll'else 'scan')
        trace,ts=timer(lambda:jax.jit(raw).trace(jx,ja))
        lower,ls=timer(trace.lower)
        exe,cs=timer(lower.compile)
        prepare[k]=[ts,ls,cs]
        jobs[k]=lambda fn=exe:fn(jx,ja)
    def invoke(k):
        t0=time.perf_counter_ns()
        v=jobs[k]()
        ret=time.perf_counter_ns()
        if k in prepare:v.block_until_ready()
        finish=time.perf_counter_ns()
        assert v.tolist()==ref
        return [(ret-t0)/1e3,(finish-t0)/1e3]
    labels=list(jobs);rng.shuffle(labels)
    first={k:invoke(k) for k in labels}
    for _ in range(4):
        rng.shuffle(labels)
        for k in labels:invoke(k)
    order=[];samples={k:[]for k in labels}
    for _ in range(31):
        rng.shuffle(labels);order.append(labels.copy())
        for k in labels:samples[k].append(invoke(k))
    med={k:[statistics.median(c)for c in zip(*vals)]for k,vals in samples.items()}
    delta={a+'-'+b:statistics.median(z[1]-w[1]for z,w in zip(samples[a],samples[b]))
           for a,b in [('scan','unroll'),('blocks','full'),('full','eager')]}
    record=dict(seed=seed,cpu=platform.machine(),affinity=sorted(os.sched_getaffinity(0)),
        jax=jax.__version__,torch=t.__version__,precision='float64',input=[b,m],steps=n,
        placement_ms=place,trace_lower_compile_ms=prepare,first_us=first,warmup=4,order=order,
        samples_us=samples,median_us=med,delta_us=delta)
    print(prepare,first,med,delta,flush=True)
    write(dest,record)
if __name__=='__main__':measure(Path(sys.argv[1]),int(sys.argv[2]))
