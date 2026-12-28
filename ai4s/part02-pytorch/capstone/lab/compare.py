"""Compare identical, prepared, full two-step gradient requests on CPU.
Time only the FX replays and compiled calls, not tracing, verification or kernel instrumentation.
"""
import os,json,time,statistics,random,sys,hashlib,re
from pathlib import Path

def main(dest,seed):
    if not __debug__:raise RuntimeError("enable assertions")
    tmp=dest.parent.resolve()/(dest.stem+'-cache')
    tmp.mkdir()
    os.environ.update(TORCHINDUCTOR_CACHE_DIR=str(tmp),TORCHINDUCTOR_COMPILE_THREADS='1',
        OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TORCH_DEVICE_BACKEND_AUTOLOAD='0')
    cpus=os.sched_getaffinity(0)
    os.sched_setaffinity(0,{min(cpus)})
    import torch as t
    from case import score,manual,setup,ids,make_fx
    t.set_num_threads(1)
    t.set_num_interop_threads(1)
    x=setup().detach().float()
    w=t.ones(2,dtype=t.float32)
    args=x,w,ids
    def make(fn):
        return t.func.grad_and_value(lambda q,w,idx:fn(q,w,idx,1/3),argnums=(0,1))
    def verify(z):
        (dx,dw),y=z
        t.testing.assert_close(dx.flatten(),x.new_tensor([0,5/9,-4/9]),atol=1e-6,rtol=0)
        t.testing.assert_close(dw,x.new_tensor([-4/9,-4/9]),atol=1e-6,rtol=0)
        t.testing.assert_close(y,x.new_tensor(19/9),atol=1e-6,rtol=0)
    fns={};trace={};fx={}
    for name,plan in [('auto',score),('explicit',manual)]:
        op=make(plan)
        start=time.perf_counter_ns()
        gm=make_fx(op)(*args)
        trace[name]=(time.perf_counter_ns()-start)/1e6
        fx[name]=gm.code
        fns[name]=gm
        fns[name+'_cpu']=t.compile(gm,fullgraph=True,backend='inductor',dynamic=False)
    def call(k):
        start=time.perf_counter_ns()
        r=fns[k](*args)
        result=(time.perf_counter_ns()-start)/1e3
        verify(r)
        return result
    rng=random.Random(seed)
    labels=list(fns)
    rng.shuffle(labels)
    first={};wrappers={}
    seen=set()
    for name in labels:
        first[name]=call(name)
        if not name.endswith('_cpu'):continue
        programs=[]
        for src in sorted(tmp.rglob('*.py')):
            if src in seen:continue
            text=src.read_text()
            if 'def call(self, args)' not in text:continue
            seen.add(src)
            segment=text[text.index('def call(self, args)'):].split('def benchmark_compiled_module')[0]
            calls=[line.strip()for line in segment.splitlines() if re.match(r'^\s*cpp_fused_\w+\(',line)]
            programs.append(dict(sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                calls=calls,wrapper=segment[:8000]))
        wrappers[name]=programs
    # Change both the input and time-specific coefficients before accepting replay.
    extra=(x.new_tensor([[-1.],[2.],[5.]]),w.new_tensor([.75,.5]),ids)
    expected=make(score)(*extra)
    for fn in fns.values():t.testing.assert_close(fn(*extra),expected,rtol=1e-5,atol=1e-6)
    for _ in range(6):
        rng.shuffle(labels)
        for name in labels:call(name)
    data={name:[]for name in labels}
    order=[]
    for _ in range(51):
        rng.shuffle(labels)
        order.append(labels.copy())
        for name in labels:data[name].append(call(name))
    diff={}
    for suffix in ['','_cpu']:
        v=[a-b for a,b in zip(data['explicit'+suffix],data['auto'+suffix])]
        diff['explicit_minus_auto'+suffix]=[statistics.median(v),sum(d<0 for d in v)]
    obj=dict(cpu=os.uname().machine,affinity=sorted(os.sched_getaffinity(0)),torch=t.__version__,
        seed=seed,trace_ms=trace,fx=fx,wrappers=wrappers,first_us=first,warm=6,order=order,
        samples_us=data,median_us={n:statistics.median(v)for n,v in data.items()},diff_us_and_wins=diff)
    print(first,obj['median_us'],diff,flush=True)
    with dest.open('x')as f:json.dump(obj,f,allow_nan=False,indent=1)
if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
