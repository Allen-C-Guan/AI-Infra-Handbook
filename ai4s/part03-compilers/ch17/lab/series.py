"""Interleaved comparisons. Window starts with resident inputs and ends at synchronization."""
from problem import *
from torch._dynamo.backends.registry import lookup_backend
from observe import profile
from device import initialize,peak
from route import closed
def measure(jobs,wait,check,seed,reps=41,warm=5,after_first=None):
    rng=random.Random(seed)
    names=list(jobs);rng.shuffle(names)
    us={k:[]for k in names}
    orders=[]
    def sample(k,verify):
        a=time.perf_counter_ns();y=jobs[k]();h=time.perf_counter_ns();wait();c=time.perf_counter_ns()
        if verify:check(k,y)
        del y
        return [(h-a)/1000,(c-a)/1000]
    wait()
    first={}
    for k in names:
        first[k]=sample(k,True)
        if after_first:after_first(k)
    for i in range(-warm,reps):
        rng.shuffle(names)
        if i>=0:orders.append(names.copy())
        for k in names:
            dt=sample(k,True)
            if i>=0:us[k].append(dt)
    medians={k:statistics.median(x[1] for x in v)for k,v in us.items()}
    return dict(seed=seed,first=first,orders=orders,us=us,median=medians)
def heap(y):
    return dict(logical=sum(map(nbytes,y)),live=unique(y),outputs=[
       [list(v.shape),list(v.stride()),v.storage_offset(),nbytes(v),v.untyped_storage().nbytes()]for v in y])
def initialize_backend(npu):
    if npu:
        air,ext=initialize()
        return t.npu.synchronize,air.get_npu_backend,lambda f:peak(f),t.npu.get_device_name(0)
    t.set_num_threads(1)
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    return lambda:None,lambda:lookup_backend('inductor'),lambda f:profile(f,'series'),os.uname().machine
def group(get,train,n,m,f,mode,npu,wait,mem,seed):
    xs=features(n,m,f,mode)
    ii=xs[2]
    fan=t.bincount(ii[1],minlength=n)
    args=trainable(xs,'npu:0'if npu else 'cpu',train)
    up=t.randn(m,f,generator=t.Generator().manual_seed(901))*.01 if train else None
    ref=step(direct,trainable(xs,train=train),up)
    dy=up.to(args[0].device)if train else None
    jobs={};records={};checked={}
    for k in ('plain','hand','base','fx'):
        fn=project if k=='hand' else direct
        if k in ('base','fx'):
            records[k]=[]
            fn=t.compile(direct,backend=closed(records[k],k=='fx',get(),select=npu and train,detail=False),dynamic=False,fullgraph=True)
        jobs[k]=lambda op=fn:step(op,args,dy)
    def check(k,y):
        err=compare(y,ref,atol=2e-4)
        if k not in checked:checked[k]=err
        else:checked[k]=[max(a,b)for a,b in zip(err,checked[k])]
    timing=measure(jobs,wait,check,seed)
    peaks={}
    for k,fn in jobs.items():
        y,r=mem(fn);check(k,y)
        peaks[k]=dict(alloc=r,retained=heap(y));del y
    print('BENCH',train,m,mode,[round(timing['median'][k],1)for k in jobs],[v['alloc']['peak']for v in peaks.values()],flush=True)
    return dict(m=m,n=n,channels=f,fan_max=int(fan.max()),isolated_dest=int((fan==0).sum()),
      topology=summary(ii),training=train,mode=mode,peaks=peaks,times=timing,records=records,errors=checked)
def main(root,npu,seed):
    root=root.resolve();root.mkdir()
    os.environ['TORCHINDUCTOR_CACHE_DIR']=str(root/'cache')
    wait,get,mem,machine=initialize_backend(npu)
    z=dict(npu=npu,machine=machine,seed=seed,cases={})
    n=2048;f=64
    cases=[(m,'even',False)for m in [256,1024,2048,4096,12288,32768]]
    cases+=[(12288,v,train)for train in (False,True)for v in ('even','hot','vacant','random')if train or v!='even']
    if npu:cases=[c for c in cases if c[1]=='even' and c[0]!=1024]
    for j,(m,mode,train)in enumerate(cases):
        t._dynamo.reset()
        k=f'{m}_{mode}_{int(train)}'
        z['cases'][k]=group(get,train,n,m,f,mode,npu,wait,mem,seed+j)
        save(root/(k+'.json'),z['cases'][k])
    save(root/'result.json',z)
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2]=='npu',int(sys.argv[3]))
