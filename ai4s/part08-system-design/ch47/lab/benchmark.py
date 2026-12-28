"""Single-request numerical floor, cohorts, continuous refill, and aged scheduling."""
from service import *
import random
def serial(work,dev):
    # Real adapter bodies with one active member. No service or database.
    out={};t0=now();tries=0
    for r in work:
        for k in r.keys():
            x=r.initial;h=r.origin(k);dt=r.span;clock=0.
            for i in range(1,r.frames+1):
                noise=draw(r,k,i)
                for _ in range(6):
                    tries+=1
                    if r.model=='mesh':row=(*x,*arrays(*labels(r,i))[0],*arrays(*labels(r,i))[1])
                    elif r.model=='adaptive':row=(x[0],noise[0],dt)
                    elif r.model=='force':row=x
                    else:row=x+noise
                    with t.inference_mode():
                        u=t.tensor([row],dtype=t.float32).to(dev)
                        val=dynamics(r.model,r.version,u).cpu().tolist()[0]
                    if r.model=='adaptive' and val[1]>.2:dt*=.5;continue
                    if r.model=='force':x,y=val[:4],val[4:]
                    elif r.model=='two-field':x,y=val,val[:1]
                    elif r.model=='adaptive':x=y=val[:1]
                    else:x=y=val
                    break
                else:raise RuntimeError('no accepted step')
                x=tuple(x);clock+=dt;h=digest([h,i,*noise,*x])
                out[f'{k.name}/{i}']=dict(values=list(x),output=y,clock=clock,history=h,draw=list(noise))
    return dict(records=out,us=(now()-t0)*.001,attempts=tries)
def serve(worker,mode,work,ref,trace=False,cap=512):
    before=worker.call(worker.engine.memory,True)
    t0=now()
    service=Service(work,worker,mode,cap,trace=trace)
    end=service.execute()
    after=worker.call(worker.engine.memory,False)
    outputs=service.db.frames()
    worst=verify(work,outputs,ref)
    report=service.report(t0,end)
    report.update(error=worst,frames=digest(outputs),workspaces=worker.engine.pool.info(),
                  device=[before,after],materials=service.inputs.stats())
    if trace:report.update(steps=service.waves,order=service.order,outputs=outputs,journal=service.log.items)
    service.close()
    return report
def compare(worker,work,seed,short=False):
    ref=oracle(work)
    direct=serial(work,worker.engine.dev)
    direct['error']=verify(work,direct['records'],ref['records'])
    modes=['fixed','fill','budget','accelerated']
    def get(k,detail=False):return serve(worker,k,work,ref['records'],detail)
    cold={k:get(k)for k in modes}
    traces={k:get(k,True)for k in modes}
    rng=random.Random(seed);orders=[];samples=[]
    for i in range(-1,7):
        rng.shuffle(modes);orders.append(modes[:])
        line={k:get(k)for k in modes}
        if i>=0:samples.append(line)
        else:warm=line
    if short:
        for k in ['budget','accelerated']:nine(traces[k]['outputs'],traces[k]['order'])
    return dict(seed=seed,requests=catalog(work),oracle=ref,serial=direct,initial=cold,
                traces=traces,warm=warm,orders=orders,rows=samples)
def extra(seed):
    return weather('A',1,5,seed),weather('B',1,1,seed),weather('C',1,4,seed,1)
def measure(dev,seed,save):
    t0=now()
    worker=Executor(dev)
    start_us=(now()-t0)*.001
    try:
        for n,(name,work) in enumerate({**streams(seed),'ragged':extra(seed)}.items()):
            x=compare(worker,work,seed+100*n,name=='known')
            x['start_worker_us']=start_us
            save(name,x)
        work=streams(seed)['mixed']
        save('limited',serve(worker,'budget',work,oracle(work)['records'],True,cap=288))
    finally:worker.close()
