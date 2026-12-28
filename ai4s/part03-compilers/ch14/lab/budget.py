"""A nonlinear edge table. Observe retained tensors, allocator events and timing separately."""
from subject import *
import contextlib,gc,statistics,time,random,subprocess
import torch.utils.checkpoint as ck
from torch._functorch import config
from torch._dynamo import utils
from torch._inductor import config as ic

def inputs():
    n=512
    x,i,l=build(n,8192,1)
    w=t.linspace(-.75,.75,32)
    check(x,i,l,n)
    return x.requires_grad_(),w.requires_grad_(),i,l
def gate(x,w):
    q=t.sin(x*w)
    return t.tanh(q+.25*q.square())
def full(x,w,i,n):return direct(gate(x,w),i,n)
def reduce_memory(x,w,i,n):return direct(gate(x,w),i,n)
def checkpointed(x,w,i,n):
    h=ck.checkpoint(gate,x,w,use_reentrant=False)
    return direct(h,i,n)
def small(region):
    def fn(x,w,i,n):return region(gate(x,w),i,n)
    return fn
ALL=['eager','checkpoint','full','low','small']
def make(key):
    if key=='eager':return full
    if key=='checkpoint':return checkpointed
    compiled=t.compile({'small':direct,'full':full,'low':reduce_memory}[key],fullgraph=True,dynamic=False)
    if key=='small':return small(compiled)
    return compiled
def configure(k):
    return config.patch(activation_memory_budget=0.)if k=='low'else contextlib.nullcontext()
def step(fn,data):
    y=fn(*data)
    grads=t.autograd.grad(y,data[:2])
    return y,*grads
def check_num(values,gold):
    result=[]
    for v,tgt in zip(values,gold):
        t.testing.assert_close(v,tgt,rtol=3e-5,atol=.003)
        result.append((v-tgt).abs().max().item())
    return result
def saved(fn,data):
    # A detached payload is owned by autograd. The list contains no tensor references.
    records=[];reads=[]
    keys={v.untyped_storage()._cdata:i for i,v in enumerate(data)}
    def pack(v):
        s=v.untyped_storage()
        records.append(dict(storage=keys.setdefault(s._cdata,len(keys)),extent=s.nbytes(),**meta(v)))
        return len(records)-1,v.detach()
    def unpack(pair):
        reads.append(pair[0]);return pair[1]
    with t.autograd.graph.saved_tensors_hooks(pack,unpack):
        out=step(fn,data)
    new={a['storage']:a['extent'] for a in records if a['storage']>=len(data)}
    return dict(tensors=records,reads=reads,extra=sum(new.values()),logical=sum(z['bytes']for z in records)),out
def profile(fn,data):
    gc.collect()
    with t.profiler.profile(activities=[t.profiler.ProfilerActivity.CPU],profile_memory=True)as p:
        with t.profiler.record_function('job14/forward'):loss=fn(*data)
        with t.profiler.record_function('job14/backward'):dx,dw=t.autograd.grad(loss,data[:2])
    ev=p.profiler.kineto_results.events()
    spans={v.name().split('/')[-1]:(v.start_ns(),v.end_ns())for v in ev if v.name().startswith('job14/')}
    ops=[];inc=[];current=0;top={'forward':0,'backward':0};end={}
    for role,(start,last)in sorted(spans.items(),key=lambda x:x[1][0]):
        top[role]=current
        for e in sorted(ev,key=lambda v:v.start_ns()):
            if not start<=e.start_ns()<=last:continue
            if e.name()=='[memory]':
                inc.append([role,e.nbytes()])
                current+=e.nbytes();top[role]=max(top[role],current)
            elif e.name().startswith(('aten::','Torch-Compiled Region','## Call CompiledFxGraph','CompiledFunction','graph_')):
                ops.append([role,e.name()])
        end[role]=current
    return dict(high=top,end=end,delta=inc,ops=ops),(loss,dx,dw)
def metrics():
    return [{name:getattr(z,name,None) for name in ('is_forward','duration_us','inductor_cumulative_compile_time_us','inductor_code_gen_cumulative_compile_time_us')} for z in utils.get_compilation_metrics()]
def isolate(key,path):
    # No in-process baseline compiled before this variant. Dedicated Inductor cache.
    os.environ['TORCHINDUCTOR_CACHE_DIR']=str(path.parent/('cache-'+key))
    t.set_num_threads(1);data=inputs();utils.clear_compilation_metrics()
    t0=time.perf_counter_ns()
    fn=make(key)
    t1=time.perf_counter_ns()
    with configure(key):
        start=time.perf_counter_ns();y=fn(*data);mid=time.perf_counter_ns();dx,dw=t.autograd.grad(y,data[:2]);last=time.perf_counter_ns()
    obs=metrics()
    raw=check_num((y,dx,dw),step(full,data))
    dump(path,dict(construct_us=(t1-t0)/1000,fw_us=(mid-start)/1000,bw_us=(last-mid)/1000,metrics=obs,error=raw))
def run(root,seed,lower):
    root.mkdir()
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    os.environ['TORCHINDUCTOR_CACHE_DIR']=str(root/'cache')
    t.set_num_threads(1);t.set_num_interop_threads(1)
    data=inputs()
    gold=step(full,data)
    keys=ALL if lower else ALL[:2]
    jobs={k:make(k)for k in keys}
    z=dict(seed=seed,arch=os.uname().machine,affinity=list(os.sched_getaffinity(0)),threads=1,
           inputs=list(map(meta,data)),loss=gold[0].item(),grad=gold[2].tolist(),records={},first={},cold={})
    for k,op in jobs.items():
        with configure(k):
            begin=time.perf_counter_ns();v=step(op,data);z['first'][k]=(time.perf_counter_ns()-begin)/1e3
            err=check_num(v,gold)
            saved_data,out=saved(op,data)
            check_num(out,gold)
            profile_data,out=profile(op,data)
            check_num(out,gold)
            z['records'][k]=dict(saved=saved_data,profile=profile_data,abs_error=err)
            print('PROFILE',k,saved_data['extra'],profile_data['high'],profile_data['end'],err,flush=True)
        path=root/(k+'.json')
        with path.with_suffix('.log').open('x')as f:subprocess.run([sys.executable,__file__,'--one',k,str(path)],stdout=f,stderr=subprocess.STDOUT,check=True)
        z['cold'][k]=load(path)
    rnd=random.Random(seed);seq=list(keys)
    z['us']={k:[]for k in keys};z['order']=[]
    for j in range(-5,41):
        rnd.shuffle(seq)
        if j>=0:z['order'].append(seq.copy())
        for k in seq:
            with configure(k):
                u=time.perf_counter_ns()
                values=step(jobs[k],data)
                dt=(time.perf_counter_ns()-u)/1e3
            check_num(values,gold)
            del values
            if j>=0:z['us'][k].append(dt)
    z['medians']={k:statistics.median(v)for k,v in z['us'].items()}
    print('TIME',z['medians'],flush=True)
    dump(root/'result.json',z)
if __name__=='__main__':
    if sys.argv[1]=='--one':isolate(sys.argv[2],Path(sys.argv[3]))
    else:run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),'--lower'in sys.argv)
