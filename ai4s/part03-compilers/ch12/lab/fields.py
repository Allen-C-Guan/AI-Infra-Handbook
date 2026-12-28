"""Four small scientific workloads. All data are synthetic; inputs are prepared on the host."""
import torch as t
from pathlib import Path
import json,math,hashlib

def store(path,obj):
    with Path(path).open('x')as f:json.dump(obj,f,indent=1,allow_nan=False)
def read(path):return json.loads(Path(path).read_text())
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def flat(x):
    if isinstance(x,(list,tuple)):return [flat(z) for z in x]
    x=x.detach().cpu()
    return t.view_as_real(x).tolist() if x.is_complex() else x.tolist()
def meta(x):
    if not isinstance(x,t.Tensor):return dict(type=type(x).__name__,value=str(x))
    def show(k):return str(k) if isinstance(k,t.SymInt) else int(k)
    return dict(shape=list(map(show,x.shape)),stride=list(map(show,x.stride())),offset=show(x.storage_offset()),
        dtype=str(x.dtype),device=str(x.device),grad=x.requires_grad)
def signature(args):return [meta(arg)for arg in t.utils._pytree.tree_leaves(args)]
def recap(x):
    return dict(spec=signature(x),digest=digest(json.dumps(flat(x),sort_keys=True)),values=flat(x))
def mesh_args(extra=0,gaps=False):
    x=t.tensor([[1,2],[3,4],[10,20],[7,11],[8,9]],dtype=t.float32)
    if gaps:
        base=x.new_full((5,5),101)
        base[:,1::2]=x
        x=base[:,1::2]
    i=t.tensor([0,1,2,4]+[0,3,2,1][:extra])
    j=t.tensor([2,2,3,3]+[4,2,1,0][:extra])
    w=x.new_tensor([1,2,-1,0]+[1,-1,2,3][:extra]).reshape(-1,1)
    return x,i,j,w

def mesh(x,src,dst,weight,expand=False,keep=False):
    send=x.index_select(0,src)
    receive=x.index_select(0,dst)
    difference=send-receive
    scale=weight.expand_as(difference) if expand else weight
    message=difference*scale
    state=x.index_add(0,dst,message)
    return (state,message) if keep else state

def reference(args):
    x,src,dst,w=map(flat,args)
    assert len(src)==len(dst)==len(w) and all(0<=i<len(x) for i in src+dst)
    y=[v.copy()for v in x];msgs=[]
    for i,j,(a,) in zip(src,dst,w):
        m=[a*(u-v)for u,v in zip(x[i],x[j])]
        msgs.append(m)
        y[j]=[u+v for u,v in zip(y[j],m)]
    return y,msgs
def check_step(x,w):
    return x+w*(x.roll(1,-1)-x)
def roll(x,w,history=False):
    series=[]
    for _ in range(4):
        x=check_step(x,w)
        series.append(x)
    return (x,t.stack(series)) if history else x
def adaptive(x,w,limit):
    y=check_step(x,w)
    if y[1]>limit:
        return check_step(y,w)
    return y+0.0
def ring_args():
    return t.tensor([4.,0.,0.,0.]),t.tensor(.25)
def ring_reference():
    x=[4.,0.,0.,0.]
    out=[]
    for r in range(4):
        prev=x
        x=[0.,0.,0.,0.]
        for j,z in enumerate(prev):
            x[j]+=z*.75
            x[(j+1)%4]+=z*.25
        out.append(x)
    return out
def spectrum_args(n=8):
    i=t.arange(n,dtype=t.float32)
    x=t.stack((1+(i%2),t.cos(i*2*t.pi/n))).unsqueeze(0)
    w=t.tensor([[2, 1j],[-1, 2+1j]],dtype=t.complex64)
    return x,w
def spectrum(x,w):
    z=t.fft.rfft(x,dim=-1)
    band=z[...,:2]
    contracted=t.einsum('bck,ck->bk',band,w)
    restored=t.nn.functional.pad(contracted,(0,z.size(-1)-2))
    return t.fft.irfft(restored,n=x.size(-1),dim=-1)
def spectrum_reference(n):
    import cmath
    x,w=spectrum_args(n);u=x[0].double().tolist();weights=w.tolist()
    spec=[sum(weights[c][k]*sum(u[c][s]*cmath.exp(-2j*math.pi*s*k/n)
                    for s in range(n))for c in range(2))for k in range(2)]
    return [[(spec[0].real+2*(spec[1]*cmath.exp(2j*math.pi*r/n)).real)/n for r in range(n)]]
def pin_args():
    return t.tensor([-1.,0.,1.,2.]),t.tensor([.5,2.])
def field(x,p):
    return p[0]*x**3+p[1]*x
def point_residual(x,p):
    second=t.func.grad(t.func.grad(field,argnums=0),argnums=0)
    return second(x,p)+field(x,p)
def physics(x,p):
    return t.vmap(point_residual,in_dims=(0,None))(x,p).square().mean()
def physics_reference(x,p):
    a,b=p.tolist()
    vals=[(i**3+6*i,i)for i in x.tolist()]
    r=[a*u+b*v for u,v in vals]
    return dict(residual=r,loss=sum(t*t for t in r)/len(r),
        gradient=[2*sum(z[i]*v for z,v in zip(vals,r))/len(r) for i in range(2)])
