"""Save finite numerical traces with the dtype and byte representation of each tensor."""
from pathlib import Path
import sys,json
import torch as t
from hashlib import sha256
def sha(data):return sha256(data).hexdigest()

def stamp(v):
    a=v.detach().cpu().contiguous()
    return dict(shape=list(a.shape),dtype=str(a.dtype),head=a.flatten()[:6].tolist(),
        sha=sha(a.flatten().view(t.uint8).numpy().tobytes()),bytes=a.numel()*a.element_size())
def load(p):return json.loads(Path(p).read_text())
def save(p,z):
    with Path(p).open('x')as f:json.dump(z,f,allow_nan=False,indent=1)


import os,random,time,math,statistics as st,contextlib
types={'half':t.float16,'bf16':t.bfloat16,'float':t.float32}
def kind(dtype):return str(dtype).split('.')[-1]
def select(dev):
    t.set_num_threads(1)
    if dev:
        import torch_npu
        t.npu.set_device(0)
        assert '950DT'in t.npu.get_device_name(0)
        t.npu.matmul.allow_hf32=False
    return 'npu:0'if dev else 'cpu'
def cpu(x):return x.detach().cpu().double()
def error(x,r):return float((cpu(x)-cpu(r)).abs().max())
def sync(dev):
    if dev!='cpu':t.npu.synchronize()
def timed(jobs,dev,seed,warm=3,count=11):
    delivered={k:[]for k in jobs}
    def pair(k):
        sync(dev)
        a=time.perf_counter_ns()
        y=jobs[k]()
        b=time.perf_counter_ns()
        sync(dev)
        c=time.perf_counter_ns()
        if len(y)==3:delivered[k].append(list(y))
        else:delivered[k].append([y[1].item(),y[2]])
        del y
        return [(b-a)/1e3,(c-a)/1e3]
    order=list(jobs);rng=random.Random(seed)
    rng.shuffle(order)
    cold={k:pair(k)for k in order};samples={k:[]for k in jobs};rows=[]
    for i in range(-warm,count):
        rng.shuffle(order)
        if i>=0:rows.append(order[:])
        for k in order:
            row=pair(k)
            if i>=0:samples[k].append(row)
    return dict(first=cold,order=rows,samples=samples,warm=warm,delivered=delivered)
