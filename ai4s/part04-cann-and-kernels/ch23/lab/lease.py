"""Charge for changing parameters. Share only within one optimization step when training."""
from chain import *

def inference(qs,versions,method):
    outputs=[]
    current=None;merged=None
    for q,revision in zip(qs,versions,strict=True):
        x,a,w=q
        if method=='version':
            if revision!=current:
                merged=a@w
                current=revision
            outputs.append(kept(x,merged))
        else:outputs.append(routes[method](*q))
    return outputs

def accumulate(qs,method):
    base=qs[0]
    a,w=leaves(base[1:]);xs=leaves([q[0] for q in qs])
    if method=='joint':u=a@w
    ys=[kept(x,u) if method=='joint' else routes[method](x,a,w)for x in xs]
    gradients=t.autograd.grad([loss(y)for y in ys],(*xs,a,w))
    return [*ys,*gradients]
def fresh_ref(qs):
    values=[reference(q)for q in qs]
    return [*[s[0]for s in values],*[s[1] for s in values],sum(s[2]for s in values),sum(s[3]for s in values)]

def stream(dims,interval,length=8):
    versions=[i//interval for i in range(length)]
    weights={v:make(dims,revision=v)[1:] for v in set(versions)}
    q=[(make(dims,frame=i)[0],*weights[v])for i,v in enumerate(versions)]
    return versions,q
def one(dims,dev,wait,seed):
    windows={};proof={}
    for interval in (1,2,8):
        ver,host=stream(dims,interval)
        qs=move_all(host,dev)
        expected=[reference(q)[0]for q in host]
        methods=['auto','flatL','flatR','batchL','batchR','version']
        jobs={k:lambda k=k:inference(qs,ver,k)for k in methods}
        proof[interval]=dict(versions=ver,
            checked={k:max(v[0]for v in errors(fn(),expected))for k,fn in jobs.items()},
            stale=[diff(y,r,None)[0]for y,r in zip(inference(qs,[0]*8,'version'),expected,strict=True)])
        windows[interval]=timing(jobs,wait,seed+interval,17)
    accum={}
    for steps in (1,4,8):
        ver,host=stream(dims,8,steps)
        qs=move_all(host,dev);expected=fresh_ref(host)
        jobs={k:lambda k=k:accumulate(qs,k)for k in ('flatL','flatR','batchR','joint')}
        err={k:max(v[0]for v in errors(fn(),expected))for k,fn in jobs.items()}
        accum[steps]=dict(errors=err,times=timing(jobs,wait,seed+steps,15))
    return dict(dims=dims,infer=windows,proof=proof,accum=accum)
def move_all(host,dev):
    objects={}
    for q in host:
        for z in q:
            if id(z)not in objects:objects[id(z)]=z.to(dev)
    return [tuple(objects[id(u)]for u in q)for q in host]
def main(root,dev,wait,seed):
    return dict(cases={k:one(d,dev,wait,seed+i*20)for i,(k,d)in enumerate(
        [('small',small),('main',principal),('thin',thin),('wide',(4,16,128,256,128))])})
if __name__=='__main__':serial(main)
