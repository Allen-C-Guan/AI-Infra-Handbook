"""A classroom force calculation with the released Haiku filter. It is not a physical trajectory model."""
import os,sys,json,hashlib,math,itertools
from pathlib import Path
import jax
import jax.numpy as j
import numpy as np
import haiku as hk
from jax.flatten_util import ravel_pytree
from jaxpm.nn import NeuralSplineFourierFilter
here=Path(__file__).resolve().parent
contract=json.loads((here/'contract.json').read_text())
def sha(x):return hashlib.sha256(x).hexdigest()
def sid(x):
    z=np.asarray(x)
    return dict(shape=list(z.shape),dtype=str(z.dtype),sha=sha(z.tobytes()))
def err(x,y):return float(np.max(np.abs(np.asarray(x)-np.asarray(y))))
def delta(u,v):
    return [err(x,y)for x,y in zip(jax.tree.leaves(u),jax.tree.leaves(v),strict=True)]
def arrays(x):return jax.tree.map(lambda q:np.asarray(q).tolist(),x)
def net():return hk.without_apply_rng(hk.transform(lambda r,a:NeuralSplineFourierFilter()(r,a)))
def initial(n,seed):
    rng=np.random.default_rng([seed,n]);shape=(n,n,n)
    x=np.moveaxis(np.indices(shape),0,-1).reshape(-1,3)+rng.uniform(.18,.82,(n**3,3))
    v=rng.uniform(-.08,.08,x.shape)
    w=rng.normal(size=(2,*x.shape))
    z=net().init(jax.random.key(seed),j.array([.1,.8]),j.array([.5]))
    size=sum(v.size for v in jax.tree.leaves(z));assert size==576
    return j.array(x),j.array(v),z,j.array(w)
def neighborhood(x,n,linear):
    f=j.floor(x);d=x-f;cell=f.astype(j.int32)
    ids=[];w=1.
    for h in range(3):
        bit=(j.arange(8,dtype=j.int32)>>(2-h))&1
        ids.append((cell[:,h,None]+bit)%n)
        w=w*j.where(bit.astype(bool),d[:,h,None],1-d[:,h,None])
    if linear:return (ids[0]*n+ids[1])*n+ids[2],w
    return j.stack(ids,-1),w
def paint(n,index,w,mass=None):
    if mass is not None:w=w*mass[:,None]
    if index.ndim==2:return j.zeros(n**3,w.dtype).at[index].add(w).reshape((n,)*3)
    return j.zeros((n,)*3,w.dtype).at[index[...,0],index[...,1],index[...,2]].add(w)
def read(mesh,index,w):
    val=mesh.reshape((-1,)+mesh.shape[3:])[index]if index.ndim==2 else mesh[index[...,0],index[...,1],index[...,2]]
    return (val*w.reshape(w.shape+(1,)*(val.ndim-2))).sum(axis=1)
def spectra(rho,theta,a):
    axis=[j.fft.fftfreq(n,dtype=rho.dtype)*2*j.pi for n in rho.shape]
    k=j.meshgrid(*axis,indexing='ij',sparse=True)
    kk=sum(v*v for v in k)
    gain=0. if theta is None else net().apply(theta,j.sqrt(kk)/j.pi,j.atleast_1d(a))
    inv=j.where(kk==0,0.,1/j.where(kk==0,1.,kk))
    f=j.fft.fftn(rho)*inv*(1+gain)
    return [1j*(8*j.sin(v)-j.sin(2*v))/6*f for v in k]
def compute(x,theta,a,n,linear,batched,hold=None):
    index,w=neighborhood(x,n,linear)if hold is None else hold
    rho=paint(n,index,w)
    v=spectra(rho,theta,a)
    if batched:
        fields=j.fft.ifftn(j.stack(v),axes=(-3,-2,-1)).real
        return read(j.moveaxis(fields,0,-1),index,w)
    return j.stack([read(j.fft.ifftn(z).real,index,w)for z in v],-1)
def trajectory(n,linear,batched,remat=False,stale=''):
    h=1/16
    def objective(x,v,theta,test):
        def pair(state,a):
            x,v=state
            k1=compute(x,theta,a,n,linear,batched)
            u=x+h/2*v;t=v+h/2*k1
            hold=neighborhood(x,n,linear)if stale=='weights'else None
            k2=compute(u,theta,a if stale=='time'else a+h/2,n,linear,batched,hold)
            return (x+h*t,v+h*k2),None
        body=jax.checkpoint(pair)if remat else pair
        (y,z),_=jax.lax.scan(body,(x,v),j.asarray([.5,.5+h],dtype=x.dtype))
        loss=(test[0]*j.sin(y)+.5*test[1]*z).sum()/j.sqrt(j.asarray(x.shape[0],x.dtype))
        return loss,(y,z)
    return objective
def runner(n,linear,batched,remat=False,stale=''):
    return jax.value_and_grad(trajectory(n,linear,batched,remat,stale),argnums=(0,1,2),has_aux=True)
def cases():
    return {a+'.'+b:(i,j0) for i,a in enumerate(['xyz','flat']) for j0,b in enumerate(['separate','batch'])}
def packed(result):
    (loss,(y,v)),(gx,gv,gt)=result
    return loss,y,v,gx,gv,ravel_pytree(gt)[0]
def directions(n,seed,args):
    rng=np.random.default_rng([seed,n,13])
    for x in args[:3]:
        q,restore=ravel_pytree(x)
        d=rng.normal(size=q.shape)
        yield restore(j.asarray(d/np.linalg.norm(d)))
def directional(n,seed,args,out):
    f=jax.jit(trajectory(n,1,1))
    notes=[]
    for i,d in enumerate(directions(n,seed,args)):
        def cost(e):
            vec=list(args);vec[i]=jax.tree.map(lambda a,b:a+e*b,args[i],d)
            return float(f(*vec)[0])
        tangent=float(j.vdot(ravel_pytree(out[1][i])[0],ravel_pytree(d)[0]))
        samples=[]
        for eps in (2e-4,1e-5):
            a=cost(eps);b=cost(-eps);numeric=(a-b)/(2*eps)
            samples.append([eps,a,b,numeric,abs(numeric-tangent)])
        notes.append(dict(grad=tangent,rows=samples))
    return notes
