"""Connect a logical lease to two real streams. Keep strong references through the last read."""
from story import *
from contextlib import nullcontext
import torch as t
import time,random

class Fence:
    def __init__(self,l,phase,device):
        self.lease=l;self.phase=phase
        self.raw=t.npu.Event()if device else None
        self.recorded=False
    def ready(self):
        return self.recorded and (self.raw is None or self.raw.query())
    def record(self,stream):
        if self.recorded:raise RuntimeError('one event per generation')
        if self.raw is not None:self.raw.record(stream)
        self.recorded=True
    def order(self,stream):
        if not self.recorded:raise RuntimeError('missing record')
        if self.raw is not None:stream.wait_event(self.raw)
    def wait(self):
        if not self.recorded:raise RuntimeError('missing record')
        if self.raw is not None:self.raw.synchronize()
        assert self.ready()
def ctx(s):return nullcontext()if s is None else t.npu.stream(s)
class Pair:
    def __init__(self,dev,width):
        self.dev=dev
        self.device=dev!='cpu'
        self.sync=t.npu.synchronize if self.device else lambda:None
        self.writer,self.reader=[t.npu.Stream()for _ in range(2)]if self.device else [None,None]
        self.pool=t.empty((2,2,width),device=dev)
        self.width=width
        self.sync()
    def launch(self,item):
        a=item.lease
        ready=Fence(a,'computed',self.device)
        copied=Fence(a,'copied',self.device)
        assert not ready.ready()
        x,v=self.pool[a.slot].unbind(0)
        with ctx(self.writer):
            x.fill_(item.state.x)
            v.fill_(item.state.v)
            for w in item.random:v.add_(w)
            v.mul_(.5);x.add_(v,alpha=item.span)
            ready.record(self.writer)
        first=ready.ready()
        with ctx(self.reader):
            ready.order(self.reader)
            snapshot=self.pool[a.slot].clone()
            copied.record(self.reader)
        return item,ready,copied,snapshot,[first,copied.ready()]

def device_story(folder,dev,seed,order):
    d=Driver(folder,seed);pool=Pair(dev,4096)
    db=d.db
    logs=[];refs=0
    for row in schedules[order]:
        pending=[pool.launch(d.start(k,i))for i,k in enumerate(row)if k is not None]
        refs+=len(pending)
        for item,ready,copied,out,flags in reversed(pending):
            l=item.lease
            assert not db.release(l,ready)
            ready.wait();copied.wait()
            ref=d.evaluate(item)
            observed=out[:,0].cpu().tolist()
            assert observed==list(ref.result.candidate)
            assert all(t.equal(out[j],t.full_like(out[j],v))for j,v in enumerate(observed))
            value=StepResult(tuple(observed),True,ready,1,observed[0])
            message=Commit(l,ref.address,value)
            assert db.finish(item,message)=='ok'
            refs-=1
            assert db.release(l,copied)
            # The local transaction already has its own independent scalar record.
            lag=db.pending()
            delivered=db.send()
            logs.append([l.key.tag,l.base+1,l.slot,l.attempt,*flags,ready.ready(),copied.ready(),refs,lag,delivered])
    pool.sync()
    assert refs==0 and not db.buffers and not db.pending()
    report=dict(rows=logs,frames=db.visible(),pool=pool.pool.numel()*4,one=out.numel()*4)
    db.close()
    return report

def stops(dev):
    pool=Pair(dev,16)
    l=Lease(a,0,1,0)
    f=Fence(l,'computed',pool.device)
    raw=f.raw.query()if pool.device else None
    protected=f.ready()
    try:f.order(pool.reader)
    except RuntimeError:pass
    else:raise AssertionError()
    with ctx(pool.writer):
        buf=pool.pool[0]
        buf.fill_(7)
        f.record(pool.writer)
    f.wait()
    # Deliberately order the overwrite before the other stream reads. There is no race.
    with ctx(pool.writer):
        buf.fill_(19)
        changed=Fence(l,'overwrite',pool.device);changed.record(pool.writer)
    with ctx(pool.reader):
        changed.order(pool.reader)
        late=buf.clone()
        read=Fence(l,'copied',pool.device);read.record(pool.reader)
    with ctx(pool.writer):
        read.order(pool.writer)
        buf.fill_(7)
        again=Fence(l,'computed',pool.device);again.record(pool.writer)
    with ctx(pool.reader):
        again.order(pool.reader)
        owned=buf.clone()
        saved=Fence(l,'copied',pool.device);saved.record(pool.reader)
    with ctx(pool.writer):
        saved.order(pool.writer)
        buf.fill_(19)
    pool.sync()
    values=[q[0,0].item()for q in (late,owned,buf)]
    assert values==[19,7,19]
    return dict(new=raw,guarded=protected,values=values)

def cost(dev,n,seed):
    pool=Pair(dev,n)
    begin=time.perf_counter_ns
    variants=['host','event','separate']
    names=variants[:];rng=random.Random(n+seed)
    def run(name):
        pool.sync()
        if pool.device:
            base=t.npu.memory_allocated()
            t.npu.reset_peak_memory_stats()
        start=begin()
        cache=[];last=None
        for j in range(8):
            l=Lease(a,j,j+1,0)
            current=Fence(l,'computed',pool.device)
            done=Fence(l,'copied',pool.device)
            with ctx(pool.writer):
                if name=='event' and last:last.order(pool.writer)
                live=pool.pool[0] if name!='separate'else t.empty_like(pool.pool[0])
                live.fill_(j+1)
                current.record(pool.writer)
            if name=='host':current.wait()
            with ctx(pool.reader):
                if name!='host':current.order(pool.reader)
                private=live.clone()
                done.record(pool.reader)
            if name=='host':done.wait()
            cache.append((live,private,current,done))
            last=done
        submit=begin()
        pool.sync()
        end=begin()
        mem=t.npu.max_memory_allocated()-base if pool.device else None
        for i,(live,private,u,v)in enumerate(cache):
            assert u.ready()and v.ready()and t.equal(private,t.full_like(private,i+1))
        return [(submit-start)/1000,(end-start)/1000,mem]
    rng.shuffle(names)
    first={k:run(k)for k in names}
    samples={k:[]for k in variants}
    order=[]
    for j in range(-3,21):
        rng.shuffle(names)
        if j>=0:order.append(names[:])
        for k in names:
            v=run(k)
            if j>=0:samples[k].append(v)
    return dict(n=n,order=order,first=first,samples=samples,warm=3)
def all_trials(folder,dev,seed):
    f=stops(dev)
    jobs={key:device_story(folder/key,dev,seed,key)for key in schedules}
    assert jobs['plain']['frames']==jobs['move']['frames']==jobs['back']['frames']
    return dict(fences=f,stories=jobs,cost={str(n):cost(dev,n,seed)for n in (64,65536,1048576)})
