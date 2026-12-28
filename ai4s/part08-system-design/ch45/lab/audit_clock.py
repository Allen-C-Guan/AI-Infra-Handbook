"""Supplementary records, kept outside all primary comparisons."""
from pathlib import Path
import time,hashlib,json,sys,os
from run import init
now=time.perf_counter_ns
def timer_check(t,dev):
    import torch.utils.benchmark as bench
    from torch.utils.benchmark.utils.timer import timer
    count=[]
    events=[]
    x=t.ones(256,device=dev)
    def f():
        count.append(len(count))
        return x+1
    def tick():
        events.append(len(count))
        return timer()
    task=bench.Timer(stmt='f()',globals={'f':f},timer=tick,num_threads=1)
    r=task.timeit(5)
    assert len(count)==7 and r.number_per_run==5 and len(r.raw_times)==1
    q=bench.Timer(stmt='x+1',globals={'x':x},num_threads=1).blocked_autorange(min_run_time=.02)
    return dict(calls=len(count),edges=events,raw=r.raw_times,median=r.median,
       timer=timer.__module__,name=timer.__name__,automatic=dict(block=q.number_per_run,values=q.raw_times,median=q.median))
def issue(t,dev,folder):
    from candidate import workload,execute,sha
    args,ref,_=workload(459,256,'stable',dev)
    rows=[]
    if dev!='cpu':
        stream=t.npu.Stream()
        t.npu.synchronize()
    for i in range(6):
        if dev=='cpu':
            start=now();y=execute('cache',args);sent=now()
            out=y.clone();ready=now();phases=None
        else:
            host=t.npu.current_stream()
            a,b,c=[t.npu.Event(enable_timing=True) for _ in range(3)]
            t.npu.synchronize()
            start=now()
            a.record(host)
            y=execute('cache',args)
            b.record(host)
            with t.npu.stream(stream):
                stream.wait_event(b)
                out=y.clone();c.record(stream)
            sent=now();c.synchronize();ready=now()
        cpu=out.to(device='cpu',copy=True)
        copied=now()
        buf=cpu.numpy().tobytes()
        path=folder/f'{i}.bin'
        with path.open('xb')as f:
            f.write(buf);f.flush();os.fsync(f.fileno())
        durable=now()
        if dev!='cpu':phases=[a.elapsed_time(b)*1000,a.elapsed_time(c)*1000]
        assert t.equal(cpu,ref) and path.read_bytes()==buf
        rows.append(dict(us=[(z-start)/1000 for z in (sent,ready,copied,durable)],device=phases,
                 received=sha(cpu),n=len(buf)))
    return rows
def profile(t,dev,path):
    from candidate import workload,execute
    from collections import Counter
    args,ref,_=workload(459,256,'stable',dev)
    p=t.profiler
    r={}
    for name in ['loop','batch','cache','forced']:
        with p.profile(activities=[p.ProfilerActivity.CPU],record_shapes=True)as ctx:
            y=execute(name,args)
        assert t.equal(y,ref)
        counts=Counter(e.name for e in ctx.events()if e.name.startswith('aten::'))
        r[name]=dict(counts)
    return r
if __name__=='__main__':
    if not __debug__:raise RuntimeError('keep assertions')
    folder=Path(sys.argv[1]).resolve();folder.mkdir();os.chdir(folder)
    t,cfg,dev,wait=init('--npu'in sys.argv)
    cfg['audit']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result=dict(config=cfg,timer=timer_check(t,dev),external=issue(t,dev,folder))
    if dev=='cpu':result['profiler']=profile(t,dev,folder)
    with Path('extra.json').open('x')as f:json.dump(result,f,separators=(',',':'))
    print('clocks verified',dev)
