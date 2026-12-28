"""Factorial test at a single CPU thread. Compute and preparation are separate observations."""
import torch as t
from plate import *
from learn import data
from time import perf_counter_ns as now
import random,itertools

def compare_order(jobs,seed,ref,limit=1e-9,pre=None,wait=None):
    def trial(k):
        if pre:pre(k)
        if wait:wait()
        start=now()
        actual=jobs[k]()
        posted=now()
        if wait:wait()
        end=now()
        ys=actual if isinstance(actual,tuple)else (actual,)
        xs=ref if isinstance(ref,tuple)else (ref,)
        assert all(a.shape==b.shape for a,b in zip(ys,xs,strict=True))
        delta=max((a.detach().cpu().double()-b.detach().cpu().double()).abs().max().item()for a,b in zip(ys,xs))
        assert delta<=limit,(k,delta)
        return [(posted-start)/1000,(end-start)/1000,delta]
    rng=random.Random(seed);ks=list(jobs)
    cold={k:trial(k)for k in ks}
    rounds=[]
    for i in range(-2,9):
        rng.shuffle(ks)
        q={k:trial(k)for k in ks}
        if i>=0:rounds.append(q)
    return dict(seed=seed,warm=2,first=cold,rows=rounds)

def compare_science(weights,g,seed):
    x=analytic()[0].view(1,-1);target=analytic()[1:].reshape(32,1,-1)
    raw={}
    def measure(kind,w):
        x0=x
        ref=roll(x0,w,g,kind,'index',32,False)
        def sliced():
            z=array_context()
            a,b,m=z
            if kind!='native':
                # Independent array layout. Static factors may be hoisted in every legal contender.
                ha=w[0]+w[1]*(a-1)
                hb=w[0]+w[1]*(b-1)
                if kind=='static':a=a*factor(ha);b=b*factor(hb)
            v=x0.reshape(1,6,8)
            values=[]
            for _ in range(32):
                if kind=='native':v=array_step(v,z)
                else:
                    dx=v[...,1:]-v[...,:-1];dy=v[...,1:,:]-v[...,:-1,:]
                    ux=dx*a;uy=dy*b
                    if kind=='dynamic':
                        ux=ux*factor(ha+w[2]*4*dx.square())
                        uy=uy*factor(hb+w[2]*4*dy.square())
                    h=t.zeros_like(v)
                    h[...,:-1]+=ux;h[...,1:]-=ux
                    h[...,:-1,:]+=uy;h[...,1:,:]-=uy
                    v=v+m*h
                values.append(v.flatten(1))
            return t.stack(values)
        # Include mesh preparation for the fresh graph and compare again with a retained plan.
        cases={}
        for method in ('index','slots','segment'):
            cases[method]=lambda method=method:roll(x0,w,g,kind,method,32,True)
            cases[method+'-fresh']=lambda method=method:roll(x0,w,mesh(),kind,method,32,True)
        cases['array-fresh']=sliced
        if kind=='native':
            context=array_context()
            def fast():
                v=x0.reshape(1,6,8);states=[]
                for _ in range(32):
                    v=array_step(v,context)
                    states.append(v.flatten(1))
                return t.stack(states)
            cases['array']=fast
        return dict(reference=digest(ref),quality=summary(ref,x,target,g),
                    timing=compare_order(cases,seed,ref))
    for kind,w in weights.items():raw[kind]=measure(kind,w)
    return raw

def fit_cost(weights,g,seed):
    x,y,init=data(seed)
    result={}
    for kind in ['static','dynamic']:
        w=weights[kind]
        def run(path,cache,grouped):
            def job():
                z=w.detach().clone().requires_grad_()
                pre=static_gain(z,g,kind)if cache else None
                if grouped:out=one(x,z,g,kind,path,pre)
                else:out=t.cat([one(v[None,:],z,g,kind,path,pre)for v in x])
                loss=10000*(out-y).square().mean()
                dw,=t.autograd.grad(loss,z)
                return out,loss,dw,z-.001*dw
            return job
        ref=run('index',False,True)()
        jobs={f'{path}.{int(cache)}.{int(group)}':run(path,cache,group)
              for path,cache,group in itertools.product(('index','slots','segment'),(False,True),(False,True))}
        result[kind]=compare_order(jobs,seed,ref,1e-8)
    return result

def core(kind,path,cache):
    if cache:
        def update(x,w,g,c):return one(x,w,g,kind,path,c)
    else:
        def update(x,w,g,c):return one(x,w,g,kind,path)
    return update
def step_jobs(x,w,g,kind,build,paths=('index','slots')):
    jobs={}
    for path,cache,group,compile_it in itertools.product(paths,(0,1),(0,1),(0,1)):
        k=f'{path}.{cache}.{group}.{compile_it}'
        step=core(kind,path,cache)
        step=build(step,k)if compile_it else step
        def job(step=step,cache=cache,group=group):
            shared=static_gain(w,g,kind)if cache else None
            def unroll(v):
                out=[]
                for _ in range(8):
                    v=step(v,w,g,shared)
                    out.append(v)
                return t.stack(out)
            if group:return unroll(x)
            return t.cat([unroll(z[None,:])for z in x],1)
        jobs[k]=job
    return jobs
def simulation(weights,g,seed):
    x=analytic()[0].view(1,-1)
    x=t.cat([x,x*.75,x*.5,x*.25])
    w=weights['dynamic']
    ref=roll(x,w,g,'dynamic','index',8,False)
    cases={}
    for path in ['index','slots','segment']:
        for cache in (True,False):
            cases[f'{path}.{int(cache)}']=lambda path=path,cache=cache:roll(x,w,g,'dynamic',path,8,cache)
    return compare_order(cases,seed,ref)
