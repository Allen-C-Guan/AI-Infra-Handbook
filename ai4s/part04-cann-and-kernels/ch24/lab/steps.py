"""From a frame on the assigned device to energy, forces or the force-loss parameter gradient."""
from field import *
from lesson import invariant_test
from kernel import Engine,Sources

def pool(dev,dtype,root=None):
    t.set_default_dtype(t.float64)
    p=compile_table()
    ops={'out':Indexed(p,dev,dtype),'by_x':Indexed(p,dev,dtype,0),'paths':Segments(p,dev,dtype),
         'e3nn':native().to(dev,dtype)}
    eng=None
    if dev!='cpu':
        eng=Engine(root)
        ops.update(kernel=eng,xfirst=lambda *q:eng(*q,4))
    return ops,eng

def levels(ops,gather,eng):
    look={k:lambda a,fn=v:layer(a,fn)for k,v in ops.items()}
    if eng and gather:look['linked']=lambda q:layer(q,None,lambda x,y,w:gather.read(eng,x,y,w))
    return look
def central_card(fn,q,dev,dtype):
    # Symmetric perturbations in the caller's precision at its own steepest coordinates.
    u=central(fn,q.on(dev,dtype),h=.002 if dtype==t.float32 else 1e-5)
    for k in ('force','mixed'):
        i,g,z=u[k];assert abs(g-z)<(.002 if dtype==t.float32 else 1e-7),(k,g,z)
    return u
def tests(ops,dev,dtype):
    r={};rejected={};q=system();ref=oracle(q)
    for k,v in list(ops.items()):
        fn=lambda a:layer(a,v)
        tol=3e-5 if dev!='cpu' else 1e-9
        try:
            small=request(fn,q.on(dev,dtype),'train')
            data=check_all(small,ref,tol)
            geometry=exercise(fn,q,dev,dtype,tol)
            typed=invariant_test(v,convert(samples(compile_table()),dev,dtype),tol)
            c=central_card(fn,q,dev,dtype)
        except (RuntimeError,NotImplementedError) as e:
            if k!='e3nn':raise
            rejected[k]=str(e)[:360];ops.pop(k);continue
        r[k]=dict(raw=data,actions=geometry,typed=typed,central=c)
        print('tested',k,data,flush=True)
    return dict(checks=r,excluded=rejected)
def jobmenu(q,ops,eng):
    ids=Sources(q.src.cpu(),len(q.pos)) if eng else None
    programs=levels(ops,ids,eng)
    return {level:{name:lambda fn=fn,level=level:request(fn,q,level)
            for name,fn in programs.items()if not(name=='linked'and level!='energy')}
            for level in ('energy','force','train')}
def memory(jobs,wait):
    results={}
    for tag,fn in jobs.items():
        wait();a=t.npu.memory_allocated();t.npu.reset_peak_memory_stats()
        out=fn();wait();peak=t.npu.max_memory_allocated()-a
        hold=t.npu.memory_allocated()-a
        del out;wait()
        results[tag]=[peak,hold,t.npu.memory_allocated()-a]
    return results
def main(root,dev,wait,seed):
    dtype=t.float64 if dev=='cpu' else t.float32
    ops,eng=pool(dev,dtype,sys.argv[3] if dev!='cpu' else None)
    status=tests(ops,dev,dtype)
    cases={};detail={}
    for i,(n,degree) in enumerate(((7,3),(256,6),(4096,6))):
        raw=system(n,degree)
        ref=oracle(raw)
        q=raw.on(dev,dtype);menu=jobmenu(q,ops,eng)
        z=cases[n]=dict(input=raw.info(),reference=[info(v)for v in ref],errors={},times={})
        for j,(level,jobs) in enumerate(menu.items()):
            count=j+1;checks=z['errors'][level]={}
            for k,fn in jobs.items():
                checks[k]=check_all(fn(),ref[:count],.0005 if dev!='cpu' else 1e-8)
            z['times'][level]=timing(jobs,wait,seed+i*4+j,17)
            print(n,degree,level,z['times'][level]['median'],flush=True)
            if n==256:
                detail.update({level+'_'+k:v for k,v in jobs.items() if k in ('kernel','linked','out','e3nn','paths')})
        if dev!='cpu':z['memory']=memory({a+'_'+b:fn for a,v in menu.items()for b,fn in v.items()},wait)
    tr=profile(detail,root/'trace',2,seed)if eng else None
    return dict(status=status,cases=cases,events=tr)
if __name__=='__main__':serial(main)
