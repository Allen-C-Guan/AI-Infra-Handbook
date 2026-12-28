"""Test the signs from the actual reducer. Force a missing seam while the global sum remains correct."""
from plate import *
from router import Rows,Router
from bench import compare_order
from learn import check_feedback,compare

def faces(g):
    e=g.a.numel()
    probe=t.eye(e,dtype=t.double)
    # Every row sends a unit flux through just one face; expect exactly two signed contributions.
    ref=t.zeros((e,48),dtype=t.double)
    for i,(a,b)in enumerate(zip(g.a,g.b)):ref[i,a]=1.;ref[i,b]=-1.
    result={}
    for k in ('index','slots','segment'):
        out=reduce_net(probe,g,k)
        assert t.equal(out,ref)
        result[k]=dict(hash=digest(out),count=(out!=0).sum(1).tolist(),total=out.sum(1).tolist())
    return result
def revise(weights):
    old=mesh();moved=mesh(.04)
    assert old.dst.equal(moved.dst)and identity(old)!=identity(moved)
    x=analytic()[0].view(1,-1)
    w=weights['static']
    controls={}
    for k in ['direct','correct','wrong']:
        y=x;previous=static_gain(w,old,'static')
        frames=[]
        for i in range(1,13):
            g=moved if 5<=i<=9 else old
            if k=='correct'and i in [5,10]:previous=static_gain(w,g,'static')
            y=one(y,w,g,'static','slots',None if k=='direct'else previous)
            frames.append(y)
        controls[k]=t.stack(frames)
    assert t.equal(controls['correct'],controls['direct'])
    # Coordinate edit with unchanged connectivity is a software sensitivity test only.
    return dict(old=identity(old),new=identity(moved),
        errors=(controls['wrong']-controls['direct']).abs().amax((1,2)).tolist(),
        same=[old.dst.equal(moved.dst),old.geom.equal(moved.geom),old.inv.equal(moved.inv)])
def short(seed):
    # At most four incoming messages, original destination list exists. Count the cost of preparing slot tables.
    rng=t.Generator().manual_seed(seed)
    dst=tuple(int(x)for x in t.randperm(1024,generator=rng).remainder(256))
    rows=Rows(256,dst,1)
    x=t.randint(-8,9,(8,1024,4),generator=rng).double()/8
    i=t.tensor(dst)
    def native():return t.zeros((8,256,4),dtype=x.dtype).index_add(1,i,x)
    ready=Router(rows,'cpu',16)
    def built():return Router(rows,'cpu',16).run(x,rows,'slots')[0]
    return dict(id=ready.plan_id,source=digest(x),measure=compare_order(
        dict(index=native,slots=lambda:ready.run(x,rows,'slots')[0],fresh=built),seed,native(),0))
def extra(g,weights,seed):
    # Finite differences for the input and all three coefficients of a held-out objective.
    x=analytic()[0].view(1,-1);w=weights['dynamic']
    y,dx,dw=check_feedback(x,w,g,'dynamic','index',False)
    probe=t.linspace(-1.,1.,48,dtype=t.double)
    def objective(z,u):
        k=roll(z,u,g,'dynamic','slots',8)
        return float((k[-1]*probe).sum()+k[2].square().mean())
    records=[]
    for i in [19,20,48,49,50]:
        hx=t.zeros_like(x);hw=t.zeros_like(w)
        if i<48:hx[0,i]=1;ref=dx[0,i].item()
        else:hw[i-48]=1;ref=dw[i-48].item()
        step=1e-5
        est=(objective(x+step*hx,w+step*hw)-objective(x-step*hx,w-step*hw))/(2*step)
        records.append([i,ref,est,abs(est-ref)])
        assert abs(est-ref)<1e-8
    return dict(probes=faces(g),moving=revise(weights),short=short(seed),fd=records)
