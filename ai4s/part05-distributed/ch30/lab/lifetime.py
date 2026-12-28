"""One construction per sequence of distinct requests. Return every output."""
from project import *
def run(i,n,dev,p,seed,sync):
    team=Teams(i)
    shape=(64,64,64)
    keep=8
    d=4
    weights=problem(shape,seed)[1]
    gain=narrow(shape,d,keep)
    inputs=[];answers=[]
    base=tune(Block(team,problem(shape,seed),keep,'early',dev))
    base.gain=gain[:,:,:keep][base.p.box].contiguous().to(dev).unsqueeze(-1)
    for j in range(8):
        x=problem(shape,seed+j)[0]
        inputs.append(base.p.spatial(x).to(dev))
        u=t.fft.rfftn(x,dim=(1,2,3))
        v=t.einsum('oi,ixyz->oxyz',weights.to(t.complex64),u)*gain
        answers.append(base.p.spatial(t.fft.irfftn(v,s=shape,dim=(1,2,3))+x/8))
    cached=Reduced(base,d,gain,dev)
    def task(k,name):
        def f():
            op=Reduced(base,d,gain,dev,False)if name=='new'else cached if name=='reuse'else base
            out=[]
            for x in inputs[:k]:
                base.x=x
                out.append(op()[0])
            return out
        return f
    cases={}
    for k in (1,3,4,5,8):
        jobs={name:task(k,name)for name in ('regular','new','reuse')}
        ts=clocks(jobs,sync,seed+k,11 if dev!='cpu'else 5,3)
        errors={name:[compare(value,z) for value,z in zip(f(),answers[:k],strict=True)]for name,f in jobs.items()}
        cases[str(k)]=dict(times=ts,checks=errors,peak=measure(jobs,sync)if dev!='cpu'else {})
    return dict(cases=cases,inputs=list(map(stamp,inputs)),matrix=stamp(cached.M))
if __name__=='__main__':trial(run)
