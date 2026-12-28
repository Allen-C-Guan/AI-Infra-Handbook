"""Hold the supplied values fixed. Change one accumulation/statistic or gradient path."""
from world import *
def stats(dev):
    r={}
    for name,dt in [('half',t.float16),('bf16',t.bfloat16)]:
        for scale in (1,32,256):
            z=t.tensor([-.5,-.25,0.,.25,.5,.25,0.,-.25],dtype=t.float64)+scale
            def body(x,mode):
                v=x.float()if mode in ('stats','first')else x
                mean=v.mean()
                if mode=='moment':var=v.square().mean()-mean.square()
                else:var=(v-mean).square().mean()
                gain=((v-mean)*t.rsqrt(var+1e-4)).to(dt if mode!='truth'else t.float64)
                return mean,var,gain
            a=body(z,'truth')
            vals={}
            for mode in ('moment','center','stats','first'):
                x=z.float().to(dev)
                if mode!='first':x=x.to(dt)
                mean,var,gain=body(x,mode)
                ok=bool(t.isfinite(gain).all())
                vals[mode]=dict(input=kind(x.dtype),compute=kind(mean.dtype),mean=mean.item(),
                    variance=float(var)if math.isfinite(float(var))else str(float(var)),
                    finite=ok,output=stamp(gain) if ok else None,error=error(gain,a[-1])if ok else None)
            r[f'{name}/{scale}']=dict(reference=[float(a[0]),float(a[1]),a[2].tolist()],values=vals)
    return r
def precision(dev):
    rows={}
    for name,dt,n in [('half',t.float16,2048),('bf16',t.bfloat16,256)]:
        for first in (True,False):
            seq=([n]+[1.]*16 if first else [1.]*16+[n])+[-n]
            v=t.tensor(seq,dtype=dt,device=dev)
            def accumulate(wide):
                dtype=t.float32 if wide else dt
                a=t.zeros((),dtype=dtype,device=dev)
                parts=[]
                for q in v.unbind(0):
                    a=a+q.to(dtype);parts.append(a)
                return t.stack(parts).float().tolist()
            rows[f'{name}/{first}']=dict(native=v.sum().item(),explicit=v.sum(dtype=t.float32).item(),
                low=accumulate(False),high=accumulate(True),exact=sum(seq))
    return rows
def factor(dev,small,init):
    # The low-precision cast is crossed in reverse before reaching the master weight.
    w=t.nn.Parameter(t.zeros((),device=dev))
    opt=t.optim.SGD([w],lr=1.,foreach=False)
    scaler=t.amp.GradScaler(dev.split(':')[0],init_scale=init,growth_interval=20)
    y=w.half().float()*small
    scaler.scale(y).backward()
    g=w.grad.item()
    scaler.unscale_(opt)
    u=w.grad.item()
    scaler.step(opt)
    scaler.update()
    def val(q):return q if math.isfinite(q)else str(q)
    return dict(init=init,derivative=small,raw=val(g),unscaled=val(u),updated=w.item(),final=scaler.get_scale())
def run(dev):
    return dict(stats=stats(dev),accum=precision(dev),
        scales=[factor(dev,a,b)for a,b in [(2**-26,1.),(2**-26,1024.),(2.,65536.)]])
if __name__=='__main__':save(sys.argv[1],run(select('--npu'in sys.argv)))
