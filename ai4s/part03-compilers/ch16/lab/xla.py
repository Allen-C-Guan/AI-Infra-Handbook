"""Inspect XLA CPU executables, on one or four logical devices. Never count text fragments as calls."""
from reference import *
import gzip,time,statistics,random
from collections import Counter
def configure(devices,trace=False,x64=False):
    os.environ.update(JAX_PLATFORMS='cpu',JAX_ENABLE_X64=str(int(x64)),JAX_ENABLE_COMPILATION_CACHE='0',
        XLA_FLAGS=f'--xla_force_host_platform_device_count={devices} --xla_cpu_multi_thread_eigen=false'+
                  (' --xla_cpu_enable_xprof_traceme=true'if trace else ''))
    global jax,j,lax,P,NamedSharding,Mesh
    import jax,jax.numpy as j
    from jax import lax
    from jax.sharding import NamedSharding,Mesh,PartitionSpec as P
    assert len(jax.devices())==devices and jax.default_backend()=='cpu'
def step(x,a):
    return x+a*(j.roll(x,1,axis=-1)-x)
def ring(x,a,kind):
    if kind=='unroll':
        for _ in range(T):x=step(x,a)
        return x
    def body(u,_):
        y=step(u,a)
        return y,y if kind=='history'else None
    v,z=lax.scan(body,x,None,length=T,unroll=4 if kind=='four'else 1)
    return (v,z) if kind=='history'else v
def loss(x,a):return j.square(ring(x,a,'scan')).sum()
def route(kind,axis):
    md=Mesh(np.asarray(jax.devices()),('d',))
    sh=lambda spec:NamedSharding(md,spec)
    sp=sh([P('d',None),P(None,'d')][axis])
    unit=sh(P())
    hist=sh([P(None,'d',None),P(None,None,'d')][axis])
    x,a=seed()
    inputs=(jax.device_put(x,sp),jax.device_put(a,unit))
    fn=jax.value_and_grad(loss,argnums=(0,1)) if kind=='gradient'else lambda p,c:ring(p,c,kind)
    out=(unit,(sp,unit))if kind=='gradient'else (sp,hist)if kind=='history'else sp
    return fn,jax.jit(fn,in_shardings=(sp,unit),out_shardings=out),inputs
def ring_answer(out,kind):
    if kind=='gradient':
        v,(dx,da)=out
        return dict(loss=v,dx=dx,da=da)
    if kind=='history':return dict(final=out[0],history=out[1])
    return dict(final=out)
def names(text):
    return [l.strip()for l in text.splitlines()if re.search(r'\b(collective-permute|all-gather|all-reduce|all-to-all|reduce-scatter)(-start|-done)?\(',l)]
def clean(s):return re.sub(r'(?:/?[\w.-]+/)+([\w.-]+\.py)',r'\1',canon(s))
def artifacts(fn,compiled,args):
    pr=jax.make_jaxpr(fn)(*args)
    low=compiled.lower(*args)
    stable=clean(low.as_text())
    before=clean(low.compiler_ir('hlo').as_hlo_text())
    exe=low.compile()
    after=clean(exe.as_text())
    out=exe(*args);jax.block_until_ready(out)
    mem=exe.memory_analysis()
    def shape(x):
        return dict(global_size=list(x.shape),dtype=str(x.dtype),
            shards=[dict(device=int(v.device.id),shape=list(v.data.shape),slices=str(v.index))for v in x.addressable_shards])
    return dict(jaxpr=clean(pr),ops=[e.primitive.name for e in pr.jaxpr.eqns],
        stable=stable,before=before,after=after,pre_comm=names(before),post_comm=names(after),
        while_post=[s.strip()for s in after.splitlines()if ' while('in s],
        memory={k:getattr(mem,k+'_size_in_bytes')for k in ('argument','output','temp','alias')},
        inputs=[shape(x)for x in args],outputs=[shape(x)for x in jax.tree.leaves(out)]),exe,out
def events(exe,args,folder,tag):
    path=folder/tag
    with jax.profiler.trace(str(path)):
        with jax.profiler.TraceAnnotation('measure16/'+tag):
            got=exe(*args);jax.block_until_ready(got)
    f,=path.rglob('*.trace.json.gz')
    with gzip.open(f)as trace:rows=json.load(trace)['traceEvents']
    spans=[v for v in rows if v.get('ph')=='X']
    marker,=[v for v in spans if v['name']=='measure16/'+tag]
    start=marker['ts'];end=start+marker['dur']
    section=[v for v in spans if start<=v['ts']<end]
    # Serialize exact names and occurrence counts; thread ids are not logical device ids.
    counts=Counter(v['name'] for v in section)
    hlo=Counter(v['name'] for v in section if 'hlo_op'in v.get('args',{})and not v['name'].startswith('end: '))
    communications=[dict(name=v['name'],op=v.get('args',{}).get('hlo_op'),start_us=round(v['ts']-start,5),
        duration_us=v['dur'])for v in section if re.fullmatch(r'(collective-permute|all-reduce|all-gather|reduce-scatter)(\.\d+)?',v['name'])]
    return dict(window_us=marker['dur'],cpu_execute=counts['TfrtCpuExecutable::Execute'],rendezvous=counts['ExecuteRendezvousCallback'],
        count=dict(sorted(hlo.items())),comm=communications,trace_sha=sha(f.read_bytes()))
def loops(dest,n):
    configure(n,True)
    ref=evolve(*seed())
    z=dict(version=jax.__version__,lib=jax.lib.__version__,devices=n,platform=jax.default_backend(),runs={})
    for axis in range(1 if n==1 else 2):
        for kind in ('unroll','scan','four','history','gradient'):
            tag=('space' if axis else 'batch')+'_'+kind
            fn,job,args=route(kind,axis)
            q,exe,got=artifacts(fn,job,args)
            q['result']=inspect(ring_answer(got,kind),ref,False)
            q['trace']=events(exe,args,dest,tag)
            z['runs'][tag]=q
            print('CASE',n,tag,len(q['ops']),len(q['pre_comm']),len(q['post_comm']),q['memory'],
                 dict(Counter(r['name'].split('.')[0]for r in q['trace']['comm'])),q['trace']['rendezvous'],flush=True)
    dump(dest/'result.json',z)
def jscatter(name):
    def kernel(base,x,idx):
        if name.startswith('slots'):
            padded=j.concatenate((x,j.zeros((1,F),x.dtype)))
            return base+j.take(padded,idx,axis=0).reshape(B,16,4,F).sum(2).sum(1)
        root=j.zeros_like(base)if name.startswith('zero')else base
        return root.at[idx].add(x)
    return kernel
def sparse_cases(dest):
    configure(1,True,True)
    z=dict(jax=jax.__version__,x64=jax.config.jax_enable_x64,runs={})
    for variant in ('direct','zero','slots'):
        for width in (32,64):
            key=variant+str(width)
            base,x,i,w=example()
            ref=sparse(base,x,i,w,variant=='zero')
            dt=np.int32 if width==32 else np.int64
            idx=table_plan(i,dt)if variant=='slots'else indices(i,B,dt)
            if variant=='slots':verify_plan(idx,i)
            args=jax.device_put((base,x,idx))
            fn=jscatter(key)
            q,exe,got=artifacts(fn,jax.jit(fn),args)
            assert args[2].dtype==dt and np.array_equal(np.asarray(args[0]),base)
            q['trace']=events(exe,args,dest,key)
            def objective(b,m,k,weights):return j.sum(fn(b,m,k)*weights)
            v,(db,dx)=jax.jit(jax.value_and_grad(objective,argnums=(0,1)))(*args,jax.device_put(w))
            if variant=='zero':
                assert not np.any(np.asarray(db))
                ref['db']=np.zeros_like(base)
            q['result']=inspect(dict(y=got,loss=v,db=db,dx=dx),ref,True)
            order=np.random.default_rng(16).permutation(E)
            new=i[order]
            ip=table_plan(new,dt)if variant=='slots'else indices(new,B,dt)
            if variant=='slots':verify_plan(ip,new)
            q['permuted']=inspect(dict(y=exe(args[0],args[1],jax.device_put(ip))),sparse(base,x,new,w,variant=='zero'),True)
            z['runs'][key]=q
            print('CASE',key,q['ops'],q['memory'],str(q['trace']['count'])[:128],flush=True)
    dump(dest/'result.json',z)
def main(output,key):
    output=output.resolve();output.mkdir()
    if key=='sparse':sparse_cases(output)
    else:loops(output,int(key))
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2])
