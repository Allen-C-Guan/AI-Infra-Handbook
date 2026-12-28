"""A periodic survey. Preserve the observation identity even with repeated coordinates."""
import torch as t,numpy as np
import hashlib,math,random,json
from pathlib import Path
from time import perf_counter_ns as now
root=Path(__file__).resolve().parent
def sha(a):return hashlib.sha256(a).hexdigest()
def label(x):return sha(np.ascontiguousarray(x,dtype='<f8').tobytes())
def small():
    return tuple(np.array(x,float)for x in ([2,6,4,0],[3.25,.5,.5,.5,2.25],[.5,1.,4.,7.,2.]))
def create(seed,repeats):
    size=4096;count=65536
    rng=np.random.default_rng([seed,repeats])
    x=rng.integers(-24,25,size)/8
    ids=rng.choice(size*32,count//repeats,replace=False)
    p=np.repeat((ids+.5)/32,repeats)
    rng.shuffle(p)
    y=rng.integers(-16,17,count)/8
    return x,p,y
def truth(x,p,y,den=None):
    den=den or len(p)
    low=np.floor(p).astype(int)
    hi=(low+1)%len(x);t0=p-low
    slope=x[hi]-x[low%len(x)]
    value=x[low%len(x)]+t0*slope
    err=value-y
    grid=np.bincount(low%len(x),err*(1-t0),len(x))+np.bincount(hi,err*t0,len(x))
    return [np.array(.5*np.sum(err**2)/den),grid/den,err*slope/den]
def groups(p,y):
    distinct,first,index,c=np.unique(p,return_index=True,return_inverse=True,return_counts=True)
    avg=np.bincount(index,y)/c
    extra=np.sum((y-avg[index])**2)
    return distinct,first,index,c,avg,extra
def allocate(a,dev,dt=t.float32):return t.as_tensor(a,dtype=dt,device=dev)
def prepared(n,p,y,dev,compress):
    if compress:q,first,m,c,avg,extra=groups(p,y)
    else:q,c,avg,extra=p,None,y,0.
    base=np.floor(q)
    i=base.astype(np.int64)%n
    return tuple(allocate(v,dev,t.long if j<2 else t.float32)if v is not None else None
        for j,v in enumerate((i,(i+1)%n,q-base,avg,c,extra)))
def evaluate(x,plan,n):
    i,j,u,target,c,extra=plan
    a=x.index_select(0,i)
    y=a+u*(x.index_select(0,j)-a)
    sq=(y-target).square()
    if c is not None:sq=c*sq
    loss=(sq.sum()+extra)*(.5/n)
    return [loss,t.autograd.grad(loss,x)[0]]
def unplanned(x,p,y):
    b=p.floor()
    i=b.long().remainder(len(x));j=(i+1).remainder(len(x))
    return evaluate(x,(i,j,p-b,y,None,0.),len(y))
def calibration(x,p,y,den,route,plan):
    if route=='own':
        first=p.floor();ii=first.long().remainder(len(x));jj=(ii+1).remainder(len(x))
        weight=p-first
    else:
        anchor,first,idx=plan
        u=p.index_select(0,first)
        low=u.floor()
        ii=low.long().remainder(len(x));jj=(ii+1).remainder(len(x))
        weight=u-low
    lo=x.index_select(0,ii)
    slope=x.index_select(0,jj)-lo
    v=lo+weight*slope
    if route!='own':
        point=v.index_select(0,idx)
        if route=='alias':v=point
        elif route=='lift':
            # Exact only while each record remains in its representative's interval.
            v=point+(p-u.index_select(0,idx))*slope.index_select(0,idx)
        else:raise ValueError(route)
    loss=(v-y).square().sum()*(.5/den)
    return [loss,*t.autograd.grad(loss,(x,p))]
def capsule(p,y,dev):
    a,b,m,*_=groups(p,y)
    return allocate(a,dev),allocate(b,dev,t.long),allocate(m,dev,t.long)
def numeric(r):return [a.detach().cpu().numpy().astype(float)for a in r]
def errors(a,b):return [float(abs(x-y).max())for x,y in zip(a,b,strict=True)]
def show(r):return [a.tolist()for a in r]
def examples(dev):
    x,p,y=small();raw=truth(x,p,y,1)
    f=allocate(x,dev).requires_grad_(True)
    pos=allocate(p,dev).requires_grad_(True)
    target=allocate(y,dev)
    token=capsule(p,y,dev)
    rows={}
    def test(z,tag):
        loc=allocate(z,dev).requires_grad_(True)
        q={'reference':show(truth(x,z,y,1))}
        for k in ['own','alias','lift']:
            q[k]=show(numeric(calibration(f,loc,target,1,k,token)))
        rows[tag]=q
    test(p,'equal')
    v=p.copy();v[1]=.625;test(v,'inside')
    v=p.copy();v[1]=1.125;test(v,'across')
    bad=prepared(4,p,y,dev,True)
    omit=show(numeric(evaluate(f,bad[:-1]+(0.,),1)))
    # Only combine equal periodic positions and identical response operators.
    return dict(input=show((x,p,y)),groups=show(groups(p,y)),trials=rows,omit=omit,
        full=show(numeric(evaluate(f,bad,1))),mean=show(truth(x,p,y)),anchor=int(token[0].numel()))
def bench(seed,rep,dev,sync):
    x,p,y=create(seed,rep);target=truth(x,p,y);n=len(y)
    field=allocate(x,dev).requires_grad_(True)
    position=allocate(p,dev).requires_grad_(True)
    obs=allocate(y,dev);sync()
    build=[];plans={}
    order=[0,1];rng=random.Random(seed+rep)
    for _ in range(9):
        rng.shuffle(order);t0={}
        for code in order:
            sync();start=now()
            tmp=prepared(len(x),p,y,dev,code)
            sync();t0[str(code)]=(now()-start)*.001;plans[code]=tmp
        build.append(t0)
    gate=capsule(p,y,dev)
    methods=dict(direct=lambda:unplanned(field,position.detach(),obs),
           point=lambda:evaluate(field,plans[0],n),group=lambda:evaluate(field,plans[1],n),
           fresh=lambda:evaluate(field,prepared(len(x),p,y,dev,True),n),
           own=lambda:calibration(field,position,obs,n,'own',gate),
           lift=lambda:calibration(field,position,obs,n,'lift',gate))
    keys=list(methods);rows=[]
    for i in range(-2,9):
        rng.shuffle(keys);trial={}
        for k in keys:
            sync();start=now()
            out=numeric(methods[k]())
            sync();end=now()
            dt=(end-start)*.001
            gaps=errors(out,target[:len(out)])
            assert gaps[0]<=2e-5 and max(gaps[1:])<=1e-6,(k,gaps)
            trial[k]=[dt,gaps]
        rows.append(trial)
    wrong=numeric(calibration(field,position,obs,n,'alias',gate))
    return dict(seed=seed,rep=rep,count=n,groups=n//rep,keys=[label(q)for q in (x,p,y)],
        stored=[sum(z.nbytes for z in plans[j]if z is not None)for j in [0,1]],
        setup=build,warm=rows[:2],rows=rows[2:],alias=errors(wrong,target),
        ref=[float(target[0]),label(target[1]),label(target[2])])
