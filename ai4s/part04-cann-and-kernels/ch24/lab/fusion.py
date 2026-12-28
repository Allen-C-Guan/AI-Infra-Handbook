"""Independent upstream tests of a grouped reverse and joint timings against recursive VJPs."""
from steps import *
from combine import Joined

def arbitrary(q,fn):
    x,y,w,g,*v=[z.detach().requires_grad_()for z in q]
    z=fn(x,y,w)
    adj=t.autograd.grad(z,(x,y,w),g,create_graph=True)
    h=t.autograd.grad(adj,(x,y,w,g),tuple(v))
    return adj,h
def evidence(eng,ref,dev):
    tests={}
    for n in (1,13,129,8193):
        rng=t.Generator().manual_seed(240)
        q=[t.randn(n,i,dtype=t.float64,generator=rng)*.2 for i in [8,4,24,19,8,4,24]]
        v=convert(q,dev,t.float32)
        gold,mix=arbitrary(q,ref)
        for k in (1,2):
            vals=eng.derive(k,v[:4 if k==1 else 7],guard=True)
            check_all(vals,gold if k==1 else mix)
        r,s=arbitrary(v,eng)
        tests[n]=dict(first=check_all(r,gold),second=check_all(s,mix))
    try:
        p=convert(samples(compile_table(),3),dev,t.float32)
        x,y,w=(v.requires_grad_() for v in p)
        a=t.autograd.grad(eng(x,y,w).sum(),x,create_graph=True)[0]
        t.autograd.grad(a.sum(),y,create_graph=True)
    except RuntimeError as exc:
        assert 'two derivative levels only'in str(exc)
        policy=str(exc)
    else:raise AssertionError("unsupported third-level graph")
    return dict(tests=tests,rejected=policy)
def main(root,dev,wait,seed):
    t.set_default_dtype(t.float64);dtype=t.float32
    assert dev!='cpu'
    base=Engine(sys.argv[3],True);eng=Joined(sys.argv[3],True)
    simple=Indexed(compile_table(),dev,dtype)
    lib=native();test=evidence(eng,lib,dev)
    audit=tests({'joint':eng},dev,dtype)
    runs={};small=system().on(dev,dtype)
    for k,fn in [('recursive',base),('joint',eng)]:
        runs[k]={}
        for stage in ('energy','force','train'):
            fn.history.clear();request(lambda q:layer(q,fn),small,stage)
            runs[k][stage]=fn.history[:]
        fn.history=None
    full=native().to(dev,dtype)
    ops={'recursive':base,'joint':eng,'indexed':simple,'library':full}
    cases={};watch={}
    for j,n in enumerate([7,256,4096]):
        q0=system(n,3 if n==7 else 6);target=oracle(q0)
        q=q0.on(dev,dtype);req=jobmenu(q,ops,eng)
        u=cases[n]=dict(errors={},times={});mem={}
        for i,(name,jobs)in enumerate(req.items()):
            for k,f in jobs.items():u['errors'][name+'_'+k]=check_all(f(),target[:i+1],.0005)
            u['times'][name]=timing(jobs,wait,seed+j*4+i,25)
            print(n,name,u['times'][name]['median'],flush=True)
            mem.update({name+'_'+k:f for k,f in jobs.items()})
        u['memory']=memory(mem,wait)
        if n==256:watch=mem
    tr=profile(watch,root/'trace',3,seed)
    return dict(audit=audit,evidence=test,build=eng.deriv,cases=cases,runs=runs,events=tr)
if __name__=='__main__':serial(main)
