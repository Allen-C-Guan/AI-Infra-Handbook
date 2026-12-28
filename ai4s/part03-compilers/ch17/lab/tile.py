"""Capacity rescue for the closed inference-only edge example. Includes writes to a full, owned output."""
from problem import *
from device import initialize
def blocked(fn,e,x,ix,w,b,size):
    if any(v.requires_grad for v in (e,x,w,b)):raise ValueError('inference only')
    if size<=0 or len(e)%size:raise ValueError('whole equal tiles only')
    y=e.new_empty((len(e),len(w)))
    for a in range(0,len(e),size):
        sub=slice(a,a+size)
        y[sub].copy_(fn(e[sub],x,ix[:,sub].contiguous(),w,b))
    return y
def run(path,seed):
    air,ext=initialize()
    n,m,f=100000,600000,128
    host=features(n,m,f)
    args=trainable(host,'npu:0',False)
    size=75000
    events=[]
    fn=t.compile(direct,backend=backend(events,False,air.get_npu_backend(),detail=False),fullgraph=True,dynamic=False)
    wait=t.npu.synchronize
    wait();t.npu.reset_peak_memory_stats();prior=t.npu.memory_allocated()
    a=time.perf_counter_ns();y=blocked(fn,*args,size);wait()
    first_us=(time.perf_counter_ns()-a)/1000
    peak=t.npu.max_memory_allocated()-prior
    now=t.npu.memory_allocated()-prior
    print('TILED',size,peak,now,len(events),first_us,flush=True)
    errors=[]
    e,x,i,w,b=host
    for u in range(0,m,4096):
        p=slice(u,u+4096)
        errors+=compare([y[p]],[ref((e[p],x,i[:,p],w,b))],atol=1e-5)
    del y
    wait();t.npu.reset_peak_memory_stats()
    warm=t.npu.memory_allocated()
    times=[]
    for j in range(13):
        a=time.perf_counter_ns();y=blocked(fn,*args,size);wait()
        dt=(time.perf_counter_ns()-a)/1000
        if j>=2:times.append(dt)
        del y
    z=dict(size=size,parts=m//size,prior=prior,peak=peak,now=now,after=warm-prior,warm_peak=t.npu.max_memory_allocated()-warm,
       steps=events,errors=errors,us=times,first_us=first_us,device=t.npu.get_device_name(0),run=seed)
    print('WARM',z['warm_peak'],len(events),statistics.median(times),flush=True)
    save(path,z)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
