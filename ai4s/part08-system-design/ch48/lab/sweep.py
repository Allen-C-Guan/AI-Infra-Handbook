"""Measure compiled gradients including the returned terminal state, at four sizes."""
from kernel import *
from time import perf_counter_ns as now
import random,re,platform
from collections import Counter
def versions():
    return {p.name:sha(p.read_bytes())for p in sorted(here.iterdir())if p.suffix in ['.py','.txt','.json']}
def inspect(obj,folder,key,n):
    src=obj.as_text()
    out=folder/(key+'.hlo.txt')
    out.write_text(src)
    mem=obj.memory_analysis()
    shapes=re.findall(r' = (s32\[[0-9,]+\])',src)
    ffts=[v.strip() for v in src.splitlines()if ' fft(' in v and ' = ' in v]
    ops=[v.strip()[:220] for v in src.splitlines()if re.search(r' = s32\[(2,)?'+str(n**3)+r',8',v) and ' fusion('in v]
    return dict(sha=sha(src.encode()),size=len(src),memory={k:getattr(mem,k+'_size_in_bytes')for k in ['temp','argument','output','alias']},
                fft=[v.split(', metadata=')[0][:205]for v in ffts],signatures=dict(Counter(shapes)),material=ops[:14])
def call(fn,args):
    start=now()
    out=jax.block_until_ready(fn(*args))
    return (now()-start)/1000,out
def special(folder,n,inputs):
    x,_,p,_=inputs
    out={}
    def compile_probe(label,fn,args):
        o=jax.jit(fn).lower(*args).compile()
        z=jax.block_until_ready(o(*args))
        rec=inspect(o,folder,label,n)
        rec.update(result=[sid(v)for v in jax.tree.leaves(z)])
        return z,rec
    for i in [0,1]:
        z,a=compile_probe('keep'+str(i),lambda x:neighborhood(x,n,i),(x,))
        y,b=compile_probe('consume'+str(i),lambda x:paint(n,*neighborhood(x,n,i)),(x,))
        out[str(i)]=dict(keep=a,consume=b)
        if not i:xyz=z;base=y
        else:
            addr=(xyz[0][:,:,0]*n+xyz[0][:,:,1])*n+xyz[0][:,:,2]
            assert err(z[0],addr)==err(z[1],xyz[1])==0 and err(y,base)<1e-10
    return out
def pack_ref(args,out,n,seed):
    return dict(seed=seed,n=n,x=arrays(args[0]),v=arrays(args[1]),params=arrays(args[2]),test=arrays(args[3]),
                output=arrays(packed(out)),goal_order=['loss','x','v','gx','gv','gtheta'])
def sweep(n,seed,folder):
    f=folder/str(n);f.mkdir()
    args=jax.block_until_ready(initial(n,seed))
    summary={};compiled={};wrong={}
    tests={**cases(),'flat.remat':(1,1,True)}
    for k,choice in tests.items():
        fn=jax.jit(runner(n,*choice))
        t0=now();lower=fn.lower(*args);t1=now()
        obj=lower.compile();t2=now()
        first,x=call(obj,args)
        compiled[k]=obj
        z=packed(x);assert all(np.isfinite(np.asarray(y)).all()for y in z)
        if k=='xyz.separate':ref=x;gold=z
        r=inspect(obj,f,k,n)
        r.update(lower_us=(t1-t0)/1000,compile_us=(t2-t1)/1000,first=first,
                 outputs=[sid(a)for a in z],delta=delta(z,gold),loss=float(z[0]))
        summary[k]=r
        assert max(r['delta'])<=1e-8
    rows=[];order=list(tests);rng=random.Random(seed+n)
    for i in range(-2,7):
        rng.shuffle(order)
        record={}
        for k in order:
            us,x=call(compiled[k],args)
            record[k]=[us,float(x[0][0])]
        rows.append(record)
    checks=directional(n,seed,args,ref)
    assert all(d['rows'][-1][-1]<2e-6 for d in checks),checks
    if n in (4,8):
        dump(folder,f'bridge{n}',pack_ref(args,ref,n,seed))
    if n==4:
        for k in ['weights','time']:
            x=jax.jit(runner(n,1,1,False,k))(*args)
            wrong[k]=delta(packed(x),gold)
        x,v,w,q=args
        ix=np.random.default_rng(seed).permutation(n**3)
        y=jax.jit(runner(n,1,1))(x[ix],v[ix],w,q[:,ix])
        a=list(packed(y));back=np.argsort(ix)
        for i in range(1,5):a[i]=a[i][back]
        wrong['permuted_back']=delta(a,gold)
        wrong['constant']=float(j.max(j.abs(j.fft.ifftn(spectra(j.ones((n,)*3),w,.5)[0]))))
        assert max(wrong['permuted_back'])<1e-8
    return dict(seed=seed,n=n,input=[sid(a)for a in jax.tree.leaves(args)],details=summary,negative=wrong,
                warm=rows[:2],rows=rows[2:],direction=checks,indices=special(f,n,args))
def dump(folder,k,x):
    with (folder/(k+'.json')).open('x')as f:json.dump(x,f,allow_nan=False,separators=(',',':'))
def main():
    import upstream
    out=Path(sys.argv[1]).resolve();out.mkdir();seed=int(sys.argv[2])
    assert jax.config.jax_enable_x64 and len(jax.devices())==1 and jax.devices()[0].platform=='cpu'
    info=dict(seed=seed,versions=versions(),python=sys.version.split()[0],arch=platform.machine(),
              cpus=sorted(os.sched_getaffinity(0)),backend=str(jax.devices()[0]))
    dump(out,'config',info)
    r=upstream.released(seed)
    dump(out,'upstream',r)
    print('released',seed,r['released'],flush=True)
    for n in contract['sizes']:
        v=sweep(n,seed,out)
        dump(out,'n'+str(n),v)
        print('measured',n,[a['memory']['temp']for a in v['details'].values()],v['negative'],flush=True)
        jax.clear_caches()
if __name__=='__main__':
    if not __debug__:raise RuntimeError('keep assertions')
    main()
