"""Two independent branches. End-to-end clocks are separate from diagnostics."""
from letters import *
from contextlib import nullcontext

def sample(i,n,d,seed,dev,kind):
    g=t.Generator().manual_seed(seed)
    z=t.randint(-2,3,(n,d),generator=g).float()/8
    w=t.randint(-2,3,(d,d),generator=g).float()/8
    a=t.arange(n*d,dtype=t.float32).view(n,d)%4
    v=a+i
    result=z@w if kind=='cube'else z.abs()*2+z
    return (v.to(dev),z.to(dev),w.to(dev)),(4*a+6,result,4*a+6+result)

def launch(data,kind,job,mark=False):
    x,z,w=data
    def stage(k,t0):return t.profiler.record_function(f'section31/{k}/{t0}')if mark else nullcontext()
    def compute(v):return v@w if kind=='cube'else v.abs()*2+v
    if job=='math':return compute(z)
    if job=='pack':return x.clone()
    pieces=int(job[3:])if job.startswith('cut')else 1
    def piece(h,v,k):
        with stage(k,'prepare'):partial=h.clone()
        with stage(k,'post'):work=dist.all_reduce(partial,async_op=True)
        if job in ('serial','comm'):
            with stage(k,'join'):work.wait()
        if job=='comm':return partial
        with stage(k,'compute'):branch=compute(v)
        if job!='serial':
            with stage(k,'join'):work.wait()
        with stage(k,'consume'):return partial+branch
    if pieces==1:return piece(x,z,0)
    return t.cat([piece(h,v,k)for k,(h,v) in enumerate(zip(x.chunk(pieces),z.chunk(pieces)))])
def functions(data,kind):
    return {name:(lambda name=name:launch(data,kind,name))
            for name in ('comm','math','serial','parallel','cut2','cut4','cut8','pack')}
sizes=[('cube',1024,256),('cube',16384,256),('cube',4096,1024),('vector',4096,1024)]
def run(i,n,dev,p,seed,sync):
    cases={}
    for index,(kind,rows,d)in enumerate(sizes):
        data,ref=sample(i,rows,d,seed+index,dev,kind)
        jobs=functions(data,kind)
        ts=clocks(jobs,sync,seed+index,25 if dev!='cpu'else 7,4)
        checks={k:equal(f(),data[0].cpu()if k=='pack'else ref[{'comm':0,'math':1}.get(k,2)]) for k,f in jobs.items()}
        cases[f'{kind}/{rows}/{d}']=dict(operand=stamp(data[0]),times=ts,checks=checks,
            peak=measure(jobs,sync)if dev!='cpu'else {})
    return dict(cases=cases)
if __name__=='__main__':trial(run)
