"""One program per process. Same HBM measurement boundaries, including first compilation."""
from problem import *
from device import initialize
def run(path,which):
    air,ext=initialize()
    n,m,f=100000,600000,128
    host=features(n,m,f)
    args=trainable(host,'npu:0',False)
    events=[]
    fn=t.compile(direct,backend=backend(events,which=='fx',air.get_npu_backend(),detail=False),
                 fullgraph=True,dynamic=False)
    wait=t.npu.synchronize
    def stats():
        wait()
        free,total=t.npu.mem_get_info()
        return dict(allocated=t.npu.memory_allocated(),reserved=t.npu.memory_reserved(),
            used=total-free,total=total,max_allocated=t.npu.max_memory_allocated(),max_reserved=t.npu.max_memory_reserved())
    wait();t.npu.reset_peak_memory_stats()
    begin=stats()
    z=dict(variant=which,graphs=events,before=begin,ext=ext.__version__,model=t.npu.get_device_name(0))
    y=fn(*args);wait()
    z['first']=stats()
    del y
    wait();t.npu.reset_peak_memory_stats()
    z['after_drop']=stats()
    y=fn(*args);wait()
    z['second']=stats()
    e,x,i,w,b=host
    err=[]
    for s in range(0,m,4096):
        p=slice(s,s+4096)
        err+=compare([y[p]],[ref((e[p],x,i[:,p],w,b))],atol=1e-5)
    z['errors']=err
    print('COLD',which,z['first']['max_allocated']-begin['allocated'],
        z['after_drop']['allocated']-begin['allocated'],z['second']['max_allocated']-z['after_drop']['allocated'],
        z['first']['used']-begin['used'],flush=True)
    save(path,z)
if __name__=='__main__':run(sys.argv[1],sys.argv[2])
