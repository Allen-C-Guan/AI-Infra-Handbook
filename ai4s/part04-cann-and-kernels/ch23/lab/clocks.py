"""Matched clocks and synchronized device windows. See chapter 23 lab guide."""
import os,sys,random,json,hashlib,math,time,statistics as st,csv
from pathlib import Path
from decimal import Decimal as D
import numpy as np
import torch as t
from typing import NamedTuple

def sha(v):return hashlib.sha256(v).hexdigest()
def info(v):
    v=v.detach().resolve_conj().cpu()
    if v.is_complex():v=t.view_as_real(v)
    a=v.contiguous().numpy()
    return dict(shape=list(a.shape),dtype=str(a.dtype),bytes=a.nbytes,sha=sha(a.tobytes()),head=a.ravel()[:6].tolist())
def load(path):return json.loads(Path(path).read_text())
def save(path,data):
    with Path(path).open('x')as out:json.dump(data,out,allow_nan=False,indent=1,ensure_ascii=False)
def setup(npu):
    t.set_num_threads(1)
    meta=dict(torch=t.__version__,git=t.version.git_version,machine=os.uname().machine)
    if npu:
        import torch_npu as ext
        if t.npu.device_count()!=1:raise ValueError("select one assigned device")
        t.npu.set_device(0)
        if '950DT' not in t.npu.get_device_name(0):raise ValueError("target 950DT only")
        t.npu.matmul.allow_hf32=False
        meta.update(device=t.npu.get_device_name(0),ext=ext.__version__,revision=ext.version.git_version,
                    deterministic=t.are_deterministic_algorithms_enabled())
        return 'npu:0',t.npu.synchronize,meta
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    meta.update(threads=1,device='cpu',engines=t.backends.quantized.supported_engines)
    return 'cpu',lambda:None,meta

def timing(jobs,wait,seed,n=25,repeat=1,warm=4,prepare=None,validate=None):
    """Wait before each clock. Samples store submit, then completion, both for the whole batch."""
    def once(k):
        if prepare:prepare(k)
        wait()
        f=jobs[k]
        t0=time.perf_counter_ns()
        for _ in range(repeat):out=f()
        t1=time.perf_counter_ns();wait();t2=time.perf_counter_ns()
        if validate:validate(k,out)
        del out
        return [(t1-t0)/1000,(t2-t0)/1000]
    keys=list(jobs);rng=random.Random(seed);rng.shuffle(keys)
    first={k:once(k) for k in keys}
    times={k:[]for k in keys};orders=[]
    for i in range(-warm,n):
        rng.shuffle(keys)
        if i>=0:orders.append(keys.copy())
        for k in keys:
            row=once(k)
            if i>=0:times[k].append(row)
    med={k:st.median(a[1] for a in z)/repeat for k,z in times.items()}
    return dict(seed=seed,repeat=repeat,warm=warm,first=first,orders=orders,samples=times,median=med)

def profile(jobs,root,n=3,seed=191):
    import torch_npu as ext
    pr=ext.profiler;wait=t.npu.synchronize
    root=Path(root).resolve()
    conf=pr._ExperimentalConfig(profiler_level=pr.ProfilerLevel.Level1)
    keys=list(jobs);rng=random.Random(seed);calls=[]
    wait()
    with pr.profile(activities=[pr.ProfilerActivity.CPU,pr.ProfilerActivity.NPU],record_shapes=True,
        experimental_config=conf,on_trace_ready=pr.tensorboard_trace_handler(str(root))):
        for _ in range(n):
            rng.shuffle(keys)
            for name in keys:
                calls.append(name)
                with t.profiler.record_function('ex23/'+name):
                    y=jobs[name]();wait()
                del y
    tr,=root.rglob('trace_view.json');f=tr.with_name('kernel_details.csv')
    events=[e for e in json.loads(tr.read_text(),parse_float=str)if e.get('ph')=='X']
    spans=sorted((D(u['ts']),D(u['ts'])+D(u['dur']),u['name'][5:])for u in events if u['name'].startswith('ex23/'))
    assert [k for a,b,k in spans]==calls and all(x[1]<=y[0]for x,y in zip(spans,spans[1:]))
    t0=spans[0][0]
    windows=[dict(case=k,left=str(a-t0),right=str(b-t0),tasks=[],host=[])for a,b,k in spans]
    from bisect import bisect_right
    starts=[a for a,b,k in spans]
    def find(ts,dur):
        j=bisect_right(starts,ts)-1
        return j if j>=0 and ts+dur<=spans[j][1]+D('0.02')else None
    for u in events:
        title=u['name']
        if not title.startswith(('aten::','aclnn','AscendCL@aclrtMemcpy','MEMCPY')):continue
        ts=D(u['ts']);dur=D(u['dur']);i=find(ts,dur)
        if i is not None:windows[i]['host'].append([title,str(ts-t0),str(dur)])
    with f.open()as stream:
        for r in csv.DictReader(stream):
            ts=D(r['Start Time(us)']);dur=D(r['Duration(us)']);i=find(ts,dur)
            assert i is not None,(r['Name'],ts,dur)
            q={k:r[k]for k in ('Name','Type','Duration(us)','Stream ID','Task ID','Block Num','Input Shapes','Input Data Types','Accelerator Core')}
            q['start']=str(ts-t0)
            windows[i]['tasks'].append(q)
    return dict(windows=windows,csv=sha(f.read_bytes()),trace=sha(tr.read_bytes()))


def stamp(x):
    return dict(shape=list(x.shape),stride=list(x.stride()),dtype=str(x.dtype),
                logical=x.numel()*x.element_size(),storage=x.untyped_storage().nbytes(),
                offset=x.storage_offset(),contiguous=x.is_contiguous())

def diff(x,y,atol=1e-4,rtol=1e-4):
    assert x.shape==y.shape and x.is_complex()==y.is_complex()
    dtype=t.complex128 if x.is_complex() else t.float64
    a=x.detach().cpu().to(dtype); b=y.detach().cpu().to(dtype)
    if atol is not None:t.testing.assert_close(a,b,atol=atol,rtol=rtol)
    e=(a-b).abs()
    return [e.max().item(),(e.square().sum().sqrt()/b.abs().square().sum().sqrt().clamp_min(1e-20)).item()]

def timed(fn,wait):
    wait();a=time.perf_counter_ns();v=fn();b=time.perf_counter_ns()
    wait();c=time.perf_counter_ns()
    return v,[(b-a)/1000,(c-a)/1000]

def serial(fn,seed=0):
    # Entry point common to the separate experiment processes.
    root=Path(sys.argv[1]).resolve();root.mkdir()
    npu='--npu'in sys.argv;seed=int(sys.argv[2])
    dev,wait,about=setup(npu)
    r=fn(root,dev,wait,seed)
    save(root/'result.json',dict(about=about,seed=seed,**r))
