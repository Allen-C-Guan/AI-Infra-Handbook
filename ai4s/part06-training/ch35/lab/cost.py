"""Whole updates, clean paired clocks, plus a separate phase probe."""
from trajectory import *
import cut
def timers(jobs,sync,seed,warm,reps,align=lambda:None):
    def once(k):
        sync();align();sync()
        a=time.perf_counter_ns()
        out=jobs[k]()
        b=time.perf_counter_ns()
        sync();c=time.perf_counter_ns()
        del out
        return [(b-a)/1e3,(c-a)/1e3]
    rng=random.Random(seed)
    row=list(jobs)
    rng.shuffle(row)
    first={k:once(k)for k in row}
    samples={k:[]for k in row}
    order=[]
    for i in range(-warm,reps):
        rng.shuffle(row)
        if i>=0:order.append(row[:])
        for k in row:
            a=once(k)
            if i>=0:samples[k].append(a)
    return dict(first=first,samples=samples,order=order,warm=warm)
def measure(job):
    api=t.npu
    api.synchronize()
    start=api.memory_allocated()
    api.reset_peak_memory_stats()
    out=job()
    api.synchronize()
    extra=api.max_memory_allocated()-start
    del out
    return extra
def phases(job):
    api=t.npu
    api.synchronize()
    start=api.memory_allocated();api.reset_peak_memory_stats()
    rows=[]
    def stop(name):
        api.synchronize()
        rows.append([name,api.memory_allocated()-start,api.max_memory_allocated()-start])
        api.reset_peak_memory_stats()
    out=job(stop)
    del out
    return dict(start=start,points=rows)
def processor(dev,seed,sync):
    def update(name):
        # One fresh fixture and a functional SGD step on the shared matrix.
        a,dx,dw=cut.probe(dev,name,record=False)
        w=(t.arange(64).view(8,8)%9-4)/16
        return a,dx,dw,w.to(dev)-dw/64
    jobs={k:partial(update,k) for k in ('plain','step','region','selective','both')}
    ref=update('plain')
    errors={k:compare(f(),ref)for k,f in jobs.items()}
    assert max(max(r)for r in errors.values())<2e-5
    times=timers(jobs,sync,seed,3,13)
    return dict(times=times,errors=errors,peak={k:measure(fn)for k,fn in jobs.items()}if dev!='cpu'else {})
def train(dev,seed,n,shape,sync,quick=False):
    seq=schedule(seed,n)
    layout=mode_data(shape[0],dev,t.float32)
    data=inputs(seed,shape,dev,t.float32)
    methods={'plain':plain}
    for z in ([1,4,8,16]if n==16 else [1,4,10,20,40,100]):
        methods['k'+str(z)]=partial(manual,size=z)
    if n==16:methods['wrapped4']=partial(wrapped,size=4)
    def run(fn,mark=None):
        out,loss,dx,dp=fn(active(data),seq,layout,mark=mark)
        if mark:mark('gradient')
        new=data[1]-dp/8
        if mark:mark('update')
        return out,loss,dx,dp,new
    jobs={k:partial(run,fn)for k,fn in methods.items()}
    host=inputs(seed,shape,'cpu',t.float64)
    # Reverse in short segments to bound the host memory required by the reference.
    base=manual(active(host),seq,mode_data(shape[0],'cpu',t.float64),4)
    expected=(*base,host[1]-base[-1]/8)
    evidence={}
    for k,task in jobs.items():
        value=task()
        gap=compare(value,expected)
        for x,y in zip(value,expected,strict=True):t.testing.assert_close(x.cpu().double(),y,rtol=4e-4,atol=2e-5)
        evidence[k]=dict(gap=gap,values=[stamp(v)for v in value])
        del value
        if dev!='cpu':
            evidence[k].update(extra=measure(task),phases=phases(task))
    tms=timers(jobs,sync,seed+n,0 if quick else 1,1 if quick else 5)
    return dict(n=n,shape=shape,evidence=evidence,times=tms,reference=[stamp(v)for v in expected])
def run(dev,seed,quick=False):
    sync=t.npu.synchronize if dev!='cpu'else lambda:None
    answer=dict(processor=processor(dev,seed,sync),cases={})
    for n,shape in [(16,[128,8]if dev=='cpu'else [4096,32]),(400,[32,4]if dev=='cpu'else [512,32])]:
        answer['cases'][str(n)]=train(dev,seed,n,shape,sync,quick)
    return answer
if __name__=='__main__':
    device='cpu'
    if '--npu'in sys.argv:
        import torch_npu
        t.npu.set_device(0);device='npu:0';t.npu.matmul.allow_hf32=False
    save(sys.argv[1],run(device,int(sys.argv[2]),'--quick'in sys.argv))
