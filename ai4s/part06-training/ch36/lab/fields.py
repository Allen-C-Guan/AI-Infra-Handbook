"""Evolve a dissipative pair and a periodic ring. Keep all frames, not just the endpoint."""
from world import *
def frames(dev,name,origin,mode,n,kind):
    z=origin.to(dev).float()
    dtype=types[name]
    if mode in ('low','compute'):z=z.to(dtype)
    hist=[z.float()]
    for j in range(n):
        u=z.float() if mode in ('compute','high')else z
        if kind=='pair':diff=u.flip(0)-u;change=diff/4
        else:diff=t.roll(u,1,0)-u;change=diff/32
        if mode=='delta':
            change=change.to(dtype).float()
        z=(u+change).to(z.dtype)
        hist.append(z.float())
    return t.stack(hist).cpu().double()
def run(dev):
    result={}
    for name,base in [('half',2048),('bf16',256)]:
        for k in ['pair','ring','center']:
            if k=='pair':
                x=t.tensor([1.,0.],dtype=t.float64);n=24
            else:
                x=t.tensor([0.,4.,8.,4.,0.,-4.,-8.,-4.],dtype=t.float64)
                if k=='ring':x+=base
                n=128
            h=[x]
            for _ in range(n):
                a=h[-1]
                h.append(a+((a.flip(0)-a)/4 if k=='pair'else (a.roll(1,0)-a)/32))
            ref=t.stack(h)
            cases={}
            for m in ('low','compute','delta','high'):
                v=frames(dev,name,x,m,n,k)
                rows=[]
                for a,b in zip(v,ref,strict=True):
                    rows.append(dict(v=a.tolist(),peak=float(a.max()),contrast=float(a.max()-a.min()),
                        total=float(a.sum()),drift=float(a.sum()-x.sum()),error=error(a,b)))
                cases[m]=rows
            result[k+'_'+name]=dict(input=x.tolist(),frames=n+1,ref=ref.tolist(),cases=cases)
    return result
def spectral(dev):
    n=64;i=t.arange(n,dtype=t.float64)
    # FFT reference, and a narrow-band projection implemented as two real dot products.
    angle=2*math.pi*i/n
    basis=t.stack([(angle*3).cos(),-(angle*3).sin()],1)/n
    z=t.cos(3*angle+.7)*.18+t.sin(5*angle)*.9
    rows={}
    for base in (0,256,2048):
        x=z+base
        ref=t.view_as_real(t.fft.rfft(x,norm='forward')[3])
        close=x@basis;t.testing.assert_close(ref,close,rtol=1e-9,atol=1e-10)
        cases={}
        for name,dtype in types.items():
            for scheme in ('cast','center','centermm','rawmm'):
                q=(x-base if scheme in ('center','centermm')else x).float().to(dev)
                u=q.to(dtype)
                if scheme in ('cast','center'):u=u.float()
                w=basis.to(dev,u.dtype)
                v=cpu((u.unsqueeze(0)@w).squeeze(0))
                mag=float(v.norm())
                da=math.atan2(float(v[1]),float(v[0]))-math.atan2(float(ref[1]),float(ref[0]))
                cases[name+'/'+scheme]=dict(reim=v.tolist(),amp=mag,angle=math.remainder(da,2*math.pi)if mag>1e-6 else None,
                     error=error(v,ref),input=kind(u.dtype))
        rows[str(base)]=dict(ref=ref.tolist(),cases=cases)
    return rows
def force(dev):
    # Forces from relative positions. Vary only the location of the conversion.
    rows={}
    for name,dt in [('half',t.float16),('bf16',t.bfloat16)]:
        T=2048 if dt==t.float16 else 256
        for mode in ('first','after','full'):
            x=t.tensor([T,T+1.],device=dev,requires_grad=True)
            p=t.tensor(.5,device=dev,requires_grad=True)
            u=x.to(dt).float()if mode=='first'else x
            q=u[1]-u[0]
            if mode=='after':q=q.to(dt).float()
            y=p*q.square()/2
            dx,=t.autograd.grad(y,x,create_graph=True)
            f=-dx
            obj=(f-t.tensor([1.,-1.],device=dev)).square().mean()
            gx,gp=t.autograd.grad(obj,(x,p))
            rows[name+'/'+mode]=dict(q=q.item(),energy=y.item(),force=f.tolist(),loss=obj.item(),dx=gx.tolist(),dp=gp.item())
    return rows
if __name__=='__main__':
    dev=select('--npu'in sys.argv)
    save(sys.argv[1],dict(fields=run(dev),spectral=spectral(dev),force=force(dev)))
