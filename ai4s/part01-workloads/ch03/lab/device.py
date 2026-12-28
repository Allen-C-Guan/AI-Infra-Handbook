"""Optional stream-join and .item probe. Run only on an assigned accelerator."""
from pathlib import Path
import sys,time,json,random
import torch

def fields(dev):
    # Binary fractions, same expected values as flow.fork().
    x=torch.tensor([2.,3.,4.],device=dev)
    y=torch.tensor([-1.,2.,1.],device=dev)
    return x,y

def parts(x,y):
    a=x*2
    b=y.clone()
    for _ in range(16):b=(b+1)-1
    return a,b

def check():
    a,b=parts(*fields('cpu'))
    assert (a+b).tolist()==[3.,8.,9.]
    return (a+b).tolist()

def probe(dev,lib,early):
    x,y=fields(dev)
    hub=lib.current_stream()
    branch=lib.Stream()
    start,own,extra,done=[lib.Event(enable_timing=True) for _ in range(4)]
    lib.synchronize()
    before=time.perf_counter_ns()
    start.record(hub)
    with lib.stream(branch):
        branch.wait_event(start)
        b=y.clone()
        for _ in range(16):b=(b+1)-1
        extra.record(branch)
    a=x*2
    stamp=a.sum()
    own.record(hub)
    if early:
        t0=time.perf_counter_ns()
        scalar=stamp.item()
        waited=time.perf_counter_ns()-t0
        assert scalar==18.
    hub.wait_event(extra)
    out=a+b
    done.record(hub)
    sent=time.perf_counter_ns()
    done.synchronize()
    fence=time.perf_counter_ns()
    if not early:
        t0=time.perf_counter_ns()
        scalar=stamp.item()
        waited=time.perf_counter_ns()-t0
        assert scalar==18.
    ok=out.cpu().tolist()
    if ok!=[3.,8.,9.]:raise AssertionError(ok)
    delivered=time.perf_counter_ns()
    # Keep all inputs and branch results alive to this point.
    return dict(host_to_record_ns=sent-before,host_to_fence_ns=fence-before,host_to_check_ns=delivered-before,
                host_scalar_range_ns=waited,main_ms=start.elapsed_time(own),joined_ms=start.elapsed_time(done))

def main(dev,path):
    ref=check()
    if dev=='cpu':result={'cpu_reference':ref,'accelerator':None}
    else:
        kind,sep,num=dev.partition(':')
        if not sep or not num.isdecimal() or kind not in ('cuda','npu'):raise ValueError(dev)
        if kind=='npu':import torch_npu
        lib=getattr(torch,kind);lib.set_device(dev)
        result=dict(device=dev,torch=torch.__version__,reference=ref,rounds=[])
        if kind=='npu':result['torch_npu']=torch_npu.__version__
        rng=random.Random(304)
        for i in range(16):
            for early in rng.sample([False,True],2):
                result['rounds'].append(dict(index=i,scalar=early,**probe(dev,lib,early)))
    with path.open('x')as f:json.dump(result,f,indent=2)
if __name__=='__main__':main(sys.argv[1],Path(sys.argv[2]))
