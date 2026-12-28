"""Compare distributed pencils against a direct sum of selected transverse coefficients.
Both use the local real FFT in z. Fixed weights, inference only.
"""
from operator30 import *
from packed import tune

def spectrum(shape,d):
    x,y,z=shape
    selected=[]
    for n in (x,y):
        k=t.arange(n)
        selected.append(k[t.minimum(k,n-k)<d])
    return selected

def narrow(shape,d,k):
    x,y,z=shape
    a,b=spectrum(shape,d)
    m=t.zeros(x,y,dtype=t.float32)
    m[a[:,None],b[None,:]]=1
    return mask(shape,k)*m[:,:,None]

def tables(scheme,depth):
    x,y,z=scheme.shape
    k,l=spectrum(scheme.shape,depth)
    k,l=t.meshgrid(k,l,indexing='ij')
    i,j=t.meshgrid(t.arange(x)[scheme.physical[0]],t.arange(y)[scheme.physical[1]],indexing='ij')
    ang=2*t.pi*(k.double().reshape(-1,1)*i.flatten()/x+l.double().reshape(-1,1)*j.flatten()/y)
    a,b=ang.cos().float(),ang.sin().float()
    # Interleave each real / imaginary pair on both axes.
    M=t.stack((a,b,-b,a),-1).reshape(*a.shape,2,2).permute(0,2,1,3).contiguous()
    return M.view(a.shape[0]*2,a.shape[1]*2),k.flatten(),l.flatten()

class Reduced:
    def __init__(self,base,d,gain,device,profile=True):
        self.b=base
        start=time.perf_counter_ns()
        mat,k,l=tables(base.p,d)
        self.M=mat.to(device)
        self.h=gain[k,l,:base.p.keep].contiguous().to(device)
        if profile and device!='cpu':t.npu.synchronize()
        self.setup=(time.perf_counter_ns()-start)/1e3
    def __call__(self):
        b=self.b
        x,y,z=b.p.shape
        keep=b.p.keep
        a=t.view_as_real(t.fft.rfft(b.x,dim=-1))[:,:,:,:keep]
        u=a.permute(0,3,1,2,4).contiguous().reshape(3*keep,-1)
        v=u@self.M.T
        dist.all_reduce(v)
        modes=v.view(3,keep,-1,2)*self.h.T.unsqueeze(-1)
        zc=b.w@modes.reshape(3,-1)
        local=(zc.view(3*keep,-1)@self.M)/(x*y)
        out=local.reshape(3,keep,*b.x.shape[1:3],2).permute(0,2,3,1,4).contiguous()
        value=t.fft.irfft(t.view_as_complex(zero_fill(out,z//2+1)),n=z,dim=-1)
        return (value+b.x/8,)

def run(i,n,dev,p,seed,sync):
    team=Teams(i)
    s=(64,64,64);keep=8
    vals=problem(s,seed)
    x,w,_=vals
    cases={}
    for depth in (1,2,4,8,16,32):
        gain=narrow(s,depth,keep)
        ref=(t.fft.irfftn(t.einsum('oi,ixyz->oxyz',w.to(t.complex64),
            t.fft.rfftn(x,dim=(1,2,3)))*gain,s=s,dim=(1,2,3))+x/8,)
        models={k:Block(team,vals,keep,k,dev)for k in ('pencil','early')}
        for v in models.values():v.gain=gain[:,:,:v.p.keep][v.p.box].contiguous().to(dev).unsqueeze(-1)
        strong=Block(team,vals,keep,'early',dev)
        strong.gain=models['early'].gain
        models['regular']=tune(strong)
        sync()
        proj=Reduced(models['early'],depth,gain,dev)
        jobs={**models,'projection':proj}
        # Compare a one-off request without a persistent projection matrix separately.
        ts=clocks(jobs,sync,seed+depth,17 if dev!='cpu'else 7,4)
        cold={}
        if depth in (1,4,16):
            coldjobs={'cached':proj,'rebuild':lambda:Reduced(models['early'],depth,gain,dev,False)(),
                      'regular':models['regular']}
            cold=clocks(coldjobs,sync,seed+depth,9 if dev!='cpu'else 5,2)
            models['early'].audit(coldjobs['rebuild'](),ref)
        checks={k:models['early'].audit(f(),ref)for k,f in jobs.items()}
        cases[str(depth)]=dict(times=ts,cold=cold,shape=s,cut=keep,checks=checks,
            matrix=stamp(proj.M),gain=stamp(proj.h),setup_us=proj.setup,
            reduce_elements=int(proj.M.shape[0]*3*keep),
            storage={k:stamp(m.gain)['bytes']for k,m in models.items()},
            peak=measure(jobs,sync)if dev!='cpu'else {})
    return dict(inputs=list(map(stamp,vals[:2])),cases=cases)
if __name__=='__main__':trial(run)
