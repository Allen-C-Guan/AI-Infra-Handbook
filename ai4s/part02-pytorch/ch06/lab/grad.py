"""Autograd observes saved tensors at backward, not just the numerical result at forward."""
import sys,json
from pathlib import Path
import torch
from torch.fx.experimental.proxy_tensor import make_fx
from torch._functorch.aot_autograd import aot_function
from functorch.compile import make_boxed_func
from request import batch,serial,upstream
from observe import Boundary

def call(x,i,s):return x.index_add(0,i,s)
def local(x,i,s):return x.clone().index_add_(0,i,s)
def mutate(x,i,s):return x.index_add_(0,i,s)
def kept(x,i,s):
    v=x[2:4]
    y=x.index_add(0,i,s)
    return y,v
def compact(x,i,s):return call(x,i,s.detach())
def bad(x,i,s):
    v=x[2:4]
    y=x.index_add_(0,i,s)
    return y,v

def walk(alpha):
    x,i,s=batch();g=upstream()
    y=x.requires_grad_().index_add(0,i,s.requires_grad_(),alpha=alpha)
    node=y.grad_fn
    saved=[n for n in dir(node)if n.startswith('_saved_')]
    ptr=node._saved_index.data_ptr()==i.data_ptr()
    source_is_saved=node._saved_source is not None
    with Boundary() as b:
        dx,ds=torch.autograd.grad(y,(x,s),g)
    assert torch.equal(dx,g) and torch.equal(ds,alpha*g[i]) and ptr
    return dict(node=type(node).__name__,saved=saved,same_index=ptr,
                source_is_saved=source_is_saved,dx=dx.tolist(),ds=ds.tolist(),
                ops=[u['func']for u in b.trace])

def error(kind):
    x,i,s=batch();g=upstream()
    x.requires_grad_(True);s.requires_grad_(True)
    before=i._version;where='forward'
    try:
        if kind=='out':torch.index_add(x,0,i,s,out=torch.empty_like(x))
        if kind=='leaf':mutate(x,i,s)
        y=call(x,i.clone() if kind=='saved_copy' else i,s)
        other=i.view_as(i)
        if kind=='after':
            ds=torch.autograd.grad(y,s,g)[0];other[0]=3
        elif kind=='x_only':
            # Source is constant, and no source gradient is needed.
            y=call(x,i,s.detach())
            info=[n for n in dir(y.grad_fn) if n.startswith('_saved_')]
            missing=y.grad_fn._saved_index is None
            other[0]=3;where='backward'
            dx=torch.autograd.grad(y,x,g)[0]
            assert torch.equal(g,dx)
            return dict(saved=info,index_absent=missing,dx=dx.tolist())
        else:
            other[0]=2 if kind=='same'else 3
            where='backward'
            ds=torch.autograd.grad(y,s,g)[0]
        assert kind in ('after','saved_copy')
        assert torch.equal(ds,g[batch()[1]])
        return dict(ds=ds.tolist(),versions=[before,i._version])
    except RuntimeError as e:
        return dict(phase=where,reason=str(e).splitlines()[0],versions=[before,i._version])

def fx():
    x,i,s=batch();want=serial(x,i,s)
    data={}
    for label,f in [('local',local),('mutate',mutate),('read',call),('kept',kept),('bad',bad)]:
        for suffix,fn in [('',f),('_pure',torch.func.functionalize(f))]:
            gm=make_fx(fn)(x.clone(),i,s)
            arg=x.clone();v=arg._version
            res=gm(arg,i,s);y=res[0] if isinstance(res,tuple)else res
            assert torch.equal(y,want)
            assert torch.equal(arg,want if label in ('mutate','bad') else x)
            data[label+suffix]=dict(ops=[str(n.target)for n in gm.graph.nodes if n.op=='call_function'],
                version=arg._version-v,alias=arg.data_ptr()==y.data_ptr(),
                old=res[1].tolist() if isinstance(res,tuple)else None)
    return data

def aot():
    traces={}
    def capture(name):
        def compiler(gm,inputs):
            traces[name]=dict(code=gm.code,ops=[str(n.target)for n in gm.graph.nodes if n.op=='call_function'])
            return make_boxed_func(gm.forward)
        return compiler
    fn=aot_function(call,fw_compiler=capture('forward'),bw_compiler=capture('backward'))
    x,i,s=batch()
    z=fn(x.requires_grad_(),i,s.requires_grad_())
    dx,ds=torch.autograd.grad(z,(x,s),upstream())
    assert torch.equal(dx,upstream()) and torch.equal(ds,upstream()[i])
    return traces

def main(out):
    torch.set_num_threads(1)
    data=dict(unit=walk(1),twice=walk(2),
              order={k:error(k)for k in ('out','leaf','same','changed','saved_copy','after','x_only')},
              fx=fx(),aot=aot())
    assert data['fx']['bad']['old']!=data['fx']['kept']['old']
    x,i,s=batch();x.requires_grad_();s.requires_grad_()
    y=compact(x,i,s)
    _,ds=torch.autograd.grad(y,(x,s),upstream(),allow_unused=True)
    assert ds is None and torch.equal(y,call(x,i,s))
    data['detach']=dict(same_output=True,source_gradient=ds)
    with out.open('x')as f:json.dump(data,f,indent=1)
    print(data['unit'],data['order']['x_only'])
if __name__=='__main__':main(Path(sys.argv[1]))
