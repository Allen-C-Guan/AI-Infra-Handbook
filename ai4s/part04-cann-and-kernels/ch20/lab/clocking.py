"""Matched clocks and synchronized device windows. See chapter 20 lab guide."""
import os,sys,random,json,hashlib,math,time,statistics as st,csv
from pathlib import Path
from decimal import Decimal as D
import numpy as np
import torch as t
from typing import NamedTuple

def check(result,expected):
    if isinstance(result,t.Tensor):result=(result,)
    if isinstance(expected,t.Tensor):expected=(expected,)
    for u,v in zip(result,expected,strict=True):
        a=u.detach().cpu();b=v.detach().cpu()
        assert a.dtype==b.dtype and a.shape==b.shape
        if not t.equal(a,b):raise AssertionError((a.shape,(a-b).abs().max().item()))
def sha(v):return hashlib.sha256(v).hexdigest()
def info(v):
    a=v.detach().cpu().contiguous().numpy()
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
                with t.profiler.record_function('ex20/'+name):
                    y=jobs[name]();wait()
                del y
    tr,=root.rglob('trace_view.json');f=tr.with_name('kernel_details.csv')
    events=[e for e in json.loads(tr.read_text(),parse_float=str)if e.get('ph')=='X']
    spans=sorted((D(u['ts']),D(u['ts'])+D(u['dur']),u['name'][5:])for u in events if u['name'].startswith('ex20/'))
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
