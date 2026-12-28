"""Time-segment replay with an inner gradient. All fields are synthetic."""
from world import *
from torch.utils.checkpoint import checkpoint
from collections import Counter
from dataclasses import dataclass,replace
from functools import partial

@dataclass(frozen=True)
class Frame:
    step:int
    edge:int
    key:int
    dt:float
    owner:int

def schedule(seed,n):
    r=random.Random(seed)
    return [Frame(k,1+(k//3)%3,r.randrange(4),(4+k%3)/256,1+k%2)for k in range(n)]
def perturb(v,kind):
    if kind=='geometry':return replace(v,edge=1+v.edge%3)
    if kind=='random':return replace(v,key=(v.key+1)%4)
    if kind=='step':return replace(v,dt=v.dt/2)
    if kind=='owner':return replace(v,owner=3-v.owner)
    if kind in ('ok','rounded'):return v
    raise KeyError(kind)
def inputs(seed,shape,dev,dtype):
    g=t.Generator().manual_seed(seed)
    x=t.randint(-8,9,shape,generator=g).to(dtype).div_(16)
    target=t.randint(-8,9,shape,generator=g).to(dtype).div_(32)
    return x.to(dev),t.tensor(.375,dtype=dtype,device=dev),target.to(dev)
def mode_data(n,dev,dtype):
    # Small cyclic stencils. Ownership is represented by an index permutation.
    i=t.arange(n)
    masks=[(4+(3*i+q)%5).to(dtype).div_(8).view(-1,1).to(dev) for q in range(4)]
    # Trial 2 changes which input is supplied at the cut, leaving all internal edges unchanged.
    index={}
    for s in (1,2,3):
        for owner in (1,2):
            j=(i+s)%n
            if owner==2:j[-1],j[0]=j[0].item(),j[-1].item()
            index[s,owner]=j.to(dev)
    return masks,index
def evolve(x,w,f,layout,outer=True,log=None,where='forward'):
    if log is not None:log.append([where,'start',f.step])
    masks,indices=layout
    d=x-x.index_select(0,indices[f.edge,f.owner])
    energy=((w*.5*d.square()+d.pow(4)/32)*masks[f.key]).sum()
    if log is not None:log.append([where,'force',f.step])
    g,=t.autograd.grad(energy,x,create_graph=outer)
    z=x-f.dt*g
    if log is not None:log.append([where,'end',f.step])
    return z
def objective(y,goal):return .5*(y-goal).square().mean()
def blocks(seq,size):return [seq[j:j+size]for j in range(0,len(seq),size)]
def plain(data,seq,layout,log=None,mark=None):
    x,p,goal=data
    z=x
    for f in seq:z=evolve(z,p,f,layout,log=log)
    loss=objective(z,goal)
    if mark:mark("forward")
    dx,dp=t.autograd.grad(loss,(x,p))
    return z.detach(),loss.detach(),dx,dp
def wrapped(data,seq,layout,size,log=None,early=True,mark=None):
    x,p,goal=data;z=x
    def region(z,w,frames):
        for frame in frames:z=evolve(z,w,frame,layout,True,log,'ck')
        return z
    for part in blocks(seq,size):
        z=checkpoint(region,z,p,tuple(part),use_reentrant=False,preserve_rng_state=False,early_stop=early)
    loss=objective(z,goal)
    if log is not None:log.append(['outer','loss',-1])
    if mark:mark("forward")
    dx,dp=t.autograd.grad(loss,(x,p))
    return z.detach(),loss.detach(),dx,dp

def manual(data,seq,layout,size,log=None,kind='ok',fault=None,audit=None,mark=None):
    x,p,goal=data
    groups=blocks(seq,size)
    z=x
    saved=[]
    for part in groups:
        saved.append(z.detach())
        for frame in part:
            z=evolve(z,p,frame,layout,False,log).detach().requires_grad_()
    loss=objective(z,goal)
    if mark:mark("forward")
    cot,=t.autograd.grad(loss,z)
    out=z.detach()
    grad=t.zeros_like(p)
    for i in reversed(range(len(groups))):
        a=saved.pop().requires_grad_()
        y=a
        for frame in groups[i]:
            f=perturb(frame,kind) if frame.step==fault else frame
            if f.step==fault and kind=='rounded':
                # Keep the local derivative through a floating point cast.
                y=y.to(t.bfloat16).to(y.dtype)
            y=evolve(y,p,f,layout,True,log,'replay')
        if audit is not None:
            audit.append([groups[i][0].step,groups[i][-1].step,float((y.detach()-z.detach()).abs().max())])
        cot,dw=t.autograd.grad(y,(a,p),cot)
        grad=grad+dw
        z=a.detach()
        del a,y
    return out,loss.detach(),cot,grad

def explicit(data,seq,layout):
    # Independent analytical tangent of the discrete step and a scalar loss.
    x,p,goal=data
    v=t.linspace(-.25,.25,x.numel(),dtype=x.dtype,device=x.device).reshape_as(x)
    initial=v.clone()
    w=.5
    masks,idx=layout
    for frame in seq:
        j=idx[frame.edge,frame.owner]
        q=x-x[j]
        u=v-v[j]
        g=(p*q+q**3/8)*masks[frame.key]
        dg=(w*q+(p+3*q.square()/8)*u)*masks[frame.key]
        def add(m):return m-t.zeros_like(m).index_add(0,j,m)
        x=x-frame.dt*add(g);v=v-frame.dt*add(dg)
    return x,objective(x,goal),((x-goal)*v).mean(),initial,w
def active(values):
    x,p,goal=values
    return x.detach().requires_grad_(),p.detach().requires_grad_(),goal
def compare(actual,ref):
    return [float((v.detach().cpu().double()-w.detach().cpu().double()).abs().max())for v,w in zip(actual,ref,strict=True)]
def reference(seed,n,shape):
    data=inputs(seed,shape,'cpu',t.float64);s=schedule(seed,n);lay=mode_data(len(data[0]),'cpu',t.float64)
    ref=plain(active(data),s,lay)
    out,loss,angle,u,w=explicit(data,s,lay)
    calc=(u*ref[2]).sum()+w*ref[3]
    t.testing.assert_close(out,ref[0],rtol=1e-11,atol=1e-11)
    assert abs(float(angle-calc))<2e-12
    def perturb_loss(h):
        return plain(active((data[0]+h*u,data[1]+h*w,data[2])),s,lay)[1]
    eps=1e-5
    diff=(perturb_loss(eps)-perturb_loss(-eps))/(2*eps)
    assert abs(float(calc-diff))<1e-8
    return ref,dict(analytic=angle.item(),ad=calc.item(),fd=diff.item(),eps=eps)
def checks(dev,seed):
    dtype=t.float64 if dev=='cpu'else t.float32
    shape=(8,2)
    seq=schedule(seed,16)
    raw=inputs(seed,shape,dev,dtype)
    layout=mode_data(len(raw[0]),dev,dtype)
    ref,angle=reference(seed,16,shape)
    cases={}
    def one(label,fn,*args,**kw):
        log=[];v=fn(active(raw),seq,layout,*args,log=log,**kw)
        err=compare(v,ref)
        cases[label]=dict(log=log,errors=err,y=v[0].tolist(),loss=v[1].item(),dx=v[2].tolist(),dp=v[3].item())
        return v
    good=one('plain',plain)
    for size in (1,4,7,16):
        one('manual'+str(size),manual,size)
    for early in [True,False]:
        one('early'if early else 'whole',wrapped,4,early=early)
    for c in cases.values():assert max(c['errors'])<(1e-10 if dev=='cpu'else 3e-6),c['errors']
    for kind in ('geometry','random','step','owner','rounded'):
        audit=[]
        v=one(kind,manual,4,kind=kind,fault=6,audit=audit)
        c=cases[kind];c['local']=audit
        c['gap']=compare(v,good)
        assert c['gap'][0]==c['gap'][1]==0 and min(c['gap'][2:])>0,c['gap']
    return dict(shape=shape,frames=[vars(z)for z in seq],direction=angle,cases=cases)
if __name__=='__main__':
    dev='cpu'
    if '--npu'in sys.argv:
        import torch_npu
        t.npu.set_device(0);dev='npu:0'
    save(sys.argv[1],checks(dev,int(sys.argv[2])))
