"""One controlled spectral block. All ranks deliver their original real-space tile."""
from redistribute import *
from semantics import compare

def problem(shape,seed):
    x,y,z=shape
    rng=t.Generator().manual_seed(seed)
    def rand(*dims):return t.randint(-8,9,dims,generator=rng).float()/8
    return rand(3,x,y,z),rand(3,3),rand(3,x,y,z)

def mask(shape,keep):
    x,y,z=shape;ix=t.arange(x);iy=t.arange(y);k=t.arange(z//2+1)
    a=t.minimum(ix,x-ix)[:,None,None]
    b=t.minimum(iy,y-iy)[None,:,None]
    # Real and symmetric at k_z=0 and at a possible Nyquist plane.
    return ((3+a+2*b+3*k)%11+1).float()/16*(k<keep)

def full(x,w,keep):
    shape=x.shape[1:]
    h=t.fft.rfftn(x,dim=(1,2,3))
    z=t.einsum('oi,ixyz->oxyz',w.to(t.complex64),h)*mask(shape,keep)
    return t.fft.irfftn(z,s=shape,dim=(1,2,3))+x/8

def truth(values,keep,grad):
    x,w,g=values
    a=x.clone().requires_grad_(grad)
    b=w.clone().requires_grad_(grad)
    out=full(a,b,keep)
    if not grad:return (out,)
    dx,dw=t.autograd.grad(out,(a,b),g)
    return out.detach(),dx,dw

class Block:
    def __init__(self,team,values,keep,mode,dev,native=False):
        x,w,g=values
        shape=x.shape[1:]
        self.separate=mode=='separate'
        self.restore=mode=='restore'
        cut=keep if mode=='early' else None
        strategy=mode if mode in ('slab','pad')else 'pencil'
        p=Recipe(team,shape,1 if self.separate else 3,strategy,cut,native)
        self.p=p
        self.x=p.spatial(x).to(dev)
        self.g=p.spatial(g).to(dev)
        self.w=w.to(dev)
        h=mask(shape,keep)[:,:,:p.keep]
        self.gain=h[p.spatial_spectrum if self.restore else p.box].contiguous().to(dev).unsqueeze(-1)
    def route(self):
        plan=self.p.itinerary(self.restore)
        if self.separate:
            half=len(plan)//2
            return plan[:half]*3+plan[half:]*3
        return plan
    def __call__(self,grad=False):
        p=self.p
        x=self.x.detach().requires_grad_(grad)
        w=self.w.detach().requires_grad_(grad)
        if self.separate:h=t.cat([p.forward(q) for q in x.split(1,0)])
        else:h=p.forward(x)
        if self.restore:h=p.restore(h)
        z=(w@(h*self.gain).reshape(3,-1)).reshape(h.shape)
        if self.restore:z=p.resume(z)
        if self.separate:y=t.cat([p.inverse(q)for q in z.split(1,0)])
        else:y=p.inverse(z)
        out=y+x/8
        if not grad:return (out,)
        dx,dw=t.autograd.grad(out,(x,w),self.g)
        dist.all_reduce(dw)
        return out.detach(),dx,dw
    def audit(self,y,ref):
        return [compare(v,self.p.spatial(a) if j<2 else a,limit=2e-3 if j==2 else 1e-4)
                for j,(v,a)in enumerate(zip(y,ref,strict=True))]

def case(team,dev,sync,shape,seed,keep,names,grad=False,native=False,reps=15):
    x,w,g=problem(shape,seed)
    ref=truth((x,w,g),keep,grad)
    models={k:Block(team,(x,w,g),keep,k,dev,native)for k in names}
    jobs={k:lambda h=h:h(grad)for k,h in models.items()}
    ts=clocks(jobs,sync,seed,reps,4)
    checks={k:models[k].audit(f(),ref)for k,f in jobs.items()}
    return dict(shape=shape,keep=keep,native=native,grad=grad,inputs=[stamp(v)for v in (x,w,g)],
        times=ts,checks=checks,itineraries={k:v.route() for k,v in models.items()},
        gains={k:stamp(v.gain)for k,v in models.items()},peak=measure(jobs,sync)if dev!='cpu'else {})

def run(i,n,dev,p,seed,sync):
    team=Teams(i)
    broad=['pencil','pad','restore','separate','slab','early']
    out={}
    for j,(shape,keep)in enumerate([((16,24,32),4),((32,48,126),16),((64,96,128),4)]):
        out['x'.join(map(str,shape))]=case(team,dev,sync,shape,seed+j,keep,broad,reps=17 if dev!='cpu'else 7)
    return dict(cases=out)
if __name__=='__main__':trial(run)
