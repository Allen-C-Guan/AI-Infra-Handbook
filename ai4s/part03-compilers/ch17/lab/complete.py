"""Actual MeshGraphNet, with fixed weights and inputs. 4-step inference and full loss/backward."""
from model import *
from observe import patch,profile,evidence,lookup_backend
from series import measure
def parameters_flat(m,kind,values):
    grad={};parts={}
    for v,(name,p,key,pos) in zip(values,parameters(m,kind in ('switch','switch_jit')),strict=True):
        if pos is None:grad[key]=v
        else:parts.setdefault(key,{})[pos]=v
    for key,d in parts.items():grad[key]=t.cat([d[i]for i in range(3)],dim=1)
    return grad
def main(root,seed,data=None,lower=True,reps=31):
    root=root.resolve();root.mkdir()
    t.set_num_threads(1)
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    os.environ['TORCHINDUCTOR_CACHE_DIR']=str(root/'cache')
    z=version();z['seed']=seed;z['public']=bool(data);z['phases']={}
    x,e,g,q=inputs(data)
    z['inputs']=[summary(a)for a in (x,e,g.edge_index,q)]
    ref=make()
    for phase in ('inference','training'):
        t._dynamo.reset()
        train=phase=='training'
        paths=['plain','manual','switch','base','fx','switch_jit'] if lower else ['plain','manual','switch','fx']
        p=z['phases'][phase]=dict(paths={})
        if train:
            truth=learn(ref,ref,x,e,g,q)
            grad=parameters_flat(ref,'plain',truth[4:])
        else:
            with t.no_grad():truth=rollout(ref,x,e,g)
        jobs={};models={}
        for k in paths:
            m=make(k);m.train(train);models[k]=m
            transfer(m,k in ('switch','switch_jit'),ref)
            r=p['paths'][k]=dict(graphs=[],keys=list(m.state_dict()),errors=[])
            fn=m
            if k in ('base','fx','switch_jit'):
                target=lookup_backend('inductor')if lower else None
                fn=t.compile(m,backend=backend(r['graphs'],k=='fx',target),dynamic=False,fullgraph=True)
            def job(m=m,fn=fn):
                if train:return learn(m,fn,x,e,g,q)
                with t.no_grad():return rollout(fn,x,e,g)
            jobs[k]=job
        def check(k,a):
            r=p['paths'][k]
            if train:
                errors=compare(a[:4],truth[:4],atol=8e-5)
                got=parameters_flat(models[k],k,a[4:])
                assert got.keys()==grad.keys()
                errors+=compare([got[n]for n in grad],list(grad.values()),atol=8e-5)
            else:errors=compare(list(a),list(truth),atol=4e-6)
            if not r['errors']:
                r['errors']=errors
                r['values']=summary(a[0] if train else a[-1])
            else:r['errors']=[max(u,v)for u,v in zip(errors,r['errors'],strict=True)]
        # Trace config is constant across all compared programs. Profile memory separately.
        dest=root/phase
        owners={}
        def associate(k):
            for f in dest.rglob('output_code.py'):
                owners.setdefault(int(f.parent.name.split('.')[-1]),k)
        with patch(dest):
            p['timing']=measure(jobs,lambda:None,check,seed+int(train),reps=reps,after_first=associate)
            for k,f in jobs.items():
                m=models[k]
                m.zero_grad(set_to_none=True)
                val,alloc=profile(f,k)
                check(k,val);del val
                r=p['paths'][k]
                r['alloc']=alloc
                print('WHOLE',phase,k,p['timing']['median'][k],alloc['peak'],max(r['errors']),
                      [(len(ev['before']['nodes']),ev['rewritten'])for ev in r['graphs']],flush=True)
        p['programs']=evidence(dest,True)
        assert len(p['programs'])==len(owners)
        for program,i in zip(p['programs'],sorted(owners)):
            program['owner']=owners[i]
        order=[k for k in p['timing']['first'] if k in ('base','fx','switch_jit')]
        p['compile_order']=order
        if lower:
            assert all(len(p['paths'][k]['graphs'])==1 for k in order)
            assert all(sum(r['owner']==k for r in p['programs'])==1+int(train)for k in order)
        assert p['paths']['fx']['graphs'][0]['rewritten']==2
        save(root/(phase+'.json'),p)
    save(root/'result.json',z)
if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]),None if sys.argv[3]=='-'else sys.argv[3], '--quick'not in sys.argv, 2 if '--probe'in sys.argv else 31)
