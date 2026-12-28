"""Interventions on semantic boundaries, measured separately from compiled diagnostics."""
import sys
import torch as t
from torch.fx.experimental.proxy_tensor import make_fx
from recorder import graph
from fields import (mesh,mesh_args,reference,flat,meta,physics,pin_args,
                    physics_reference,field,spectrum_args,spectrum,store)
def overwrite(x,j,msg):
    watch=x[2]
    snapshot=watch.clone()
    x.index_add_(0,j,msg)
    return snapshot,watch
class Write(t.nn.Module):
    def forward(self,x,j,msg):return overwrite(x,j,msg)
def observe(fn):
    x,src,dst,w=mesh_args()
    msg=mesh(x,src,dst,w,keep=True)[1]
    a,b=fn(x,dst,msg)
    first=flat((a,b,x[2]))
    same=x.untyped_storage().data_ptr()==b.untyped_storage().data_ptr()
    x[2,0]+=100
    return dict(first=first,live=flat((a,b,x[2])),alias=same,view=meta(b))
def aliases():
    x,i,j,w=mesh_args();args=x,j,mesh(x,i,j,w,keep=True)[1]
    ep=t.export.export(Write(),args,strict=True)
    fun=ep.run_decompositions({})
    wrapped=fun.module()
    def repair(x,dst,m):
        snapshot,_=wrapped(x,dst,m)
        return snapshot,x[2]
    out=dict(original=graph(ep.graph_module),transformed=graph(fun.graph_module),
        contract=[[z.kind.name,z.target] for z in fun.graph_signature.output_specs],
        raw=observe(overwrite),initial=observe(ep.module()),exported=observe(wrapped),
        aot=observe(t.compile(overwrite,fullgraph=True,backend='aot_eager')),repair=observe(repair))
    assert out['raw']==out['repair']
    for tag,remove in [('pure','mutations'),('copy','mutations_and_views')]:
        converted=t.func.functionalize(overwrite,remove=remove)
        fx=make_fx(converted)(*args)
        out[tag]=dict(graph=graph(fx),execution=observe(fx))
    return out
def train_mesh():
    x,i,j,w=mesh_args()
    delta=t.tensor([[1.,2.],[3.,-4.],[5.,-2.],[-3.,7.],[9.,6.]])
    x.requires_grad_();w.requires_grad_()
    def scalar(z,c):return (mesh(z,i,j,c)*delta).sum()
    a,b=t.autograd.grad(scalar(x,w),(x,w))
    def fd(base,k,fn):
        z=t.zeros_like(base);z.flatten()[k]=1/64
        return ((fn(base+z)-fn(base-z))*32).item()
    with t.no_grad():
        d=[fd(w,n,lambda q:scalar(x,q))for n in range(4)]
        dx=[fd(x,n,lambda q:scalar(q,w))for n in range(10)]
        nonzero=w[:,0]!=0
        truncated=mesh(x,i[nonzero],j[nonzero],w[nonzero])
        assert t.equal(truncated,mesh(x,i,j,w))
    gx=t.autograd.grad((mesh(x,i[nonzero],j[nonzero],w[nonzero])*delta).sum(),w)[0]
    assert d==b.flatten().tolist() and dx==a.flatten().tolist()
    return dict(upstream=flat(delta),dx=flat(a),dw=d,removed=flat(truncated),lost=gx.flatten().tolist())
def trace_history():
    x,p=pin_args()
    def alternative(x,p):
        def one(u):
            return t.func.grad(t.func.grad(field))(u,p).detach()+field(u,p)
        return t.vmap(one)(x).square().mean()
    expected=physics_reference(x,p)
    h=1./64
    fd=[]
    for v in t.eye(2):
        fd.append(((physics(x,p+h*v)-physics(x,p-h*v))/(2*h)).item())
    def inspect(fn):
        op=t.func.grad_and_value(fn,argnums=1)
        gm=make_fx(op)(x,p)
        g,v=gm(x,p)
        return dict(gradient=g.tolist(),loss=v.item(),fx=gm.code)
    return dict(reference=expected,finite=fd,right=inspect(physics),broken=inspect(alternative))
def frequencies():
    result={}
    for n in (8,9):
        x,w=spectrum_args(n)
        z=t.fft.rfft(x,dim=-1)
        cut=z[...,:2]
        u=t.einsum('bck,ck->bk',cut,w)
        padded=t.nn.functional.pad(u,(0,z.size(-1)-2))
        guessed=t.fft.irfft(padded)
        result[n]=dict(input=flat(x),bins=flat(z),band=flat(cut),mixed=flat(u),z=meta(z),cut=meta(cut),
            same=cut.data_ptr()==z.data_ptr(),padded=flat(padded),guessed=flat(guessed),out=flat(spectrum(x,w)))
    return result
if __name__=='__main__':
    t.set_num_threads(1)
    store(sys.argv[1],dict(write=aliases(),mesh=train_mesh(),pin=trace_history(),fft=frequencies()))
