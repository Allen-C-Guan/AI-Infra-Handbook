"""A new table each time, known boundaries, or an arbitrary stream of receiver IDs."""
from fan import *

def staged(ptr,copies,dev):
    host=t.tensor(receiver(ptr),dtype=t.long)
    return (host.to(dev)+t.arange(copies,device=dev)[:,None]*8).flatten()

def plan_dense(p,dev):
    # Independent CPU incidence matrix. Its construction and upload count in the new-topology case.
    a=t.zeros((8,140),dtype=t.float32)
    a[t.tensor(receiver(p)),t.arange(140)]=1.
    return a.to(dev)

def arriving(data,name,copies,dev):
    p=boundaries(name)
    def fresh(x,key):
        # Each request begins with host offsets, not cached IDs or a cached matrix.
        ptr=host_check(x,p,copies)
        if key=='scatter':
            ids=staged(ptr,copies,dev)
            return expanded(x,ids,8*copies)
        if key=='matrix':
            return (plan_dense(ptr,dev)@x.view(copies,140,37)).view(-1,37)
        if key=='page':return dispatch(x,ptr,copies,5)[0]
        return Boundary.apply(x,None,ptr,'fan')
    return {k:lambda x,k=k:fresh(x,k)for k in ('page','fan','matrix','scatter')}

class Sorted(t.autograd.Function):
    @staticmethod
    def forward(ctx,x,ids,perm,ptr):
        ctx.save_for_backward(ids)
        return push(x.index_select(0,perm),ptr,5,-1,False,16)
    @staticmethod
    def backward(ctx,g):
        ids,=ctx.saved_tensors
        return g.index_select(0,ids),None,None,None
def unordered(items,p):
    x,d,g=items
    order=d.argsort(stable=True)
    assert d.index_select(0,order).cpu().tolist()==receiver(p,len(g)//8)
    f=lambda v:push(v,p,5,-1,False,16)
    return dict(scatter=lambda x:expanded(x,d,len(g)),index=lambda x:by_id(x,d,len(g)),
        chain=lambda x:f(x.index_select(0,order)),
        cached=lambda x:Sorted.apply(x,d,order,p),
        rebuild=lambda x:Sorted.apply(x,d,d.argsort(stable=True),p))

def main(root,dev,wait,seed):
    lib=open_fan(sys.argv[3])
    watch={};cases={}
    for c in (1,512,2048):
        name='skew';p=boundaries(name)
        data,expected=fill(dev,name,c,7)
        r=cases[c]={}
        resident=native(data);del resident['offsets'],resident['lengths']
        resident.update(page=wrap(Plan(p,5)),fan=options(p,data[1])['fan'])
        for tag,funcs in [('resident',resident),('host',arriving(data,name,c,dev))]:
            tasks=jobs(funcs,data)
            r[tag]=timed_jobs(tasks,expected,wait,seed+c,23)
        host=make(name,c,variant=7,shuffled=True)
        shuffled=tuple(v.to(dev)for v in host)
        y,dx=reference(host)
        assert t.equal(y,expected[0])
        variants=unordered(shuffled,p)
        tasks=jobs(variants,shuffled)
        r['permuted']=timed_jobs(tasks,(y,dx),wait,seed+c+1,23)
        r['hashes']=[digest(v)for v in (*shuffled,y,dx)]
        old=variants['cached']
        # Same addressable shape, new *sequence*. Deliberately keep the wrong permutation.
        changed=tuple(v.roll(1,0) if i<2 else v for i,v in enumerate(shuffled))
        bad=old(changed[0]);fixed=unordered(changed,p)['cached']
        r['bad']=float((bad.cpu()-y).abs().max())
        assert r['bad']>0
        verify(jobs({'fixed':fixed},changed)['train']['fixed'](),(y,dx.roll(1,0)))
        if c==512:watch=tasks['train']
        print('arrival',c,r['host']['train']['median'],r['permuted']['train']['median'],flush=True)
    return dict(library=lib,cases=cases,events=profile(watch,root/'trace',3,seed))
if __name__=='__main__':serial(main)
