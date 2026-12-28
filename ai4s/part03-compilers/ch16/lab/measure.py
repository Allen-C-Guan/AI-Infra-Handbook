"""Same-machine comparisons only. One process per backend. Cold calls are not isolated from peers."""
from reference import *
import time,random,statistics
def now():return time.perf_counter_ns()
def torch_suite(npu):
    from program import t,setup,function,result
    if npu:
        from ge import initialize
        air,_=initialize()
        device='npu:0';wait=t.npu.synchronize;backend=air.get_npu_backend()
    else:
        device='cpu';wait=lambda:None;backend='inductor';t.set_num_threads(1)
    tasks={};answers={};refs={}
    names=['direct64','direct32','zero64','zero32','slots64','slots32','broadcast64',
           'by_slices','slice_history','split_loss']+([]if npu else ['ring','history','objective'])
    for name in names:
        train=name in ('split_loss','objective')
        args,w,ref=setup(name,device,train);fn=function(name)
        compiled=t.compile(fn,dynamic=False,fullgraph=True,backend=backend)
        def one(argv,op=compiled,learn=train):
            y=op(*argv)
            if learn:return y,t.autograd.grad(y,argv)
            return y
        def check(y,args=args,name=name,ref=ref,learn=train):
            d=({'loss':y[0],'dx':y[1][0],'da':y[1][1]}if learn else
               {'final':y[0],'history':y[1]}if name in ('history','slice_history')else
               {'final':y}if name in ('by_slices','ring')else {'y':y})
            result(d,args,ref)
        refs[name]=args
        tasks[name]=lambda p=args,f=one:f(p)
        answers[name]=check
        if name in ('direct64','direct32','by_slices'):
            tasks['eager_'+name]=lambda op=fn,p=args:op(*p)
            answers['eager_'+name]=check
    tasks['late32']=lambda:tasks32( refs['direct64'] )
    def tasks32(args):
        b,x,i=args
        return direct32(b,x,i.to(t.int32))
    direct32=t.compile(function('direct32'),dynamic=False,fullgraph=True,backend=backend)
    answers['late32']=answers['direct32']
    # A static, independently validated host table. Charge regrouping, and H2D when applicable.
    slots=t.compile(function('slots32'),dynamic=False,fullgraph=True,backend=backend)
    index=ascending()
    def regroup():
        b,x,_=refs['slots32']
        plan=t.from_numpy(table_plan(index,np.int32)).to(device)
        return slots(b,x,plan)
    tasks['repack']=regroup;answers['repack']=answers['slots32']
    wait()
    return tasks,answers,(lambda value:wait()),t.npu.get_device_name(0)if npu else os.uname().machine
def jax_suite():
    import xla as jl
    jl.configure(1,False)
    jax=jl.jax
    tasks={};checks={};ref=evolve(*seed())
    for name in ('unroll','scan','four','history','gradient'):
        _,job,args=jl.route(name,0)
        jax.block_until_ready(args)
        tasks[name]=lambda f=job,x=args:f(*x)
        checks[name]=lambda y,n=name:inspect(jl.ring_answer(y,n),ref,False)
    return tasks,checks,jax.block_until_ready,os.uname().machine
def main(path,backend,seed_number):
    path=path.resolve()
    os.environ['TORCHINDUCTOR_CACHE_DIR']=str(path.with_suffix('.cache'))
    if backend!='npu':os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    t0=now()
    tasks,checks,wait,model=jax_suite() if backend=='jax'else torch_suite(backend=='npu')
    elapsed=(now()-t0)/1e6
    def one(k):
        start=now();got=tasks[k]();dispatch=now();wait(got);stop=now()
        checks[k](got)
        return [(dispatch-start)/1000,(stop-start)/1000]
    names=list(tasks);rnd=random.Random(seed_number)
    rnd.shuffle(names)
    first={name:one(name) for name in names}
    orders=[];samples={name:[]for name in names}
    for r in range(-6,61):
        rnd.shuffle(names)
        if r>=0:orders.append(names.copy())
        for name in names:
            dt=one(name)
            if r>=0:samples[name].append(dt)
    medians={k:statistics.median(e[1]for e in v)for k,v in samples.items()}
    pairs={}
    for a,b in [('direct32','direct64'),('late32','direct64'),('slots32','direct32'),('broadcast64','direct64'),
                ('repack','slots32'),('direct64','eager_direct64'),('four','scan'),('unroll','scan'),('history','scan'),
                ('by_slices','ring'),('slice_history','by_slices')]:
        if a not in samples or b not in samples:continue
        delta=[l[1]-r[1] for l,r in zip(samples[a],samples[b])]
        pairs[a+'-'+b]=[statistics.median(delta),sum(v<0 for v in delta)]
    z=dict(backend=backend,model=model,seed=seed_number,prepare_ms=elapsed,first=first,orders=orders,
        samples=samples,median=medians,pairs=pairs)
    dump(path,z)
    print('TIMED',backend,medians,pairs,flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
