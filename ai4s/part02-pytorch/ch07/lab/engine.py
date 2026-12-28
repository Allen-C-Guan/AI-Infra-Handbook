"""Trace only tiny CPU scalars. Tensor hooks observe incoming cotangents; Node hooks observe execution."""
import gc, math
import torch as t

def values(xs):
    return [None if q is None else q.detach().item() for q in xs]

def diamond(request,reverse=False):
    x=t.tensor(2.,dtype=t.float64,requires_grad=True)
    h=x.square()
    if reverse:
        b=h.square();a=h*3
    else:
        a=h*3;b=h.square()
    loss=a+b
    nodes={name:z.grad_fn for name,z in [('sum',loss),('left',a),('right',b),('shared',h)]}
    nodes['leaf']=h.grad_fn.next_functions[0][0]
    assert nodes['left'].next_functions[0][0] is nodes['shared']
    assert nodes['right'].next_functions[0][0] is nodes['shared']
    names={v:k for k,v in nodes.items()}
    table={k:[v.name(),[[names.get(g),index]for g,index in v.next_functions]] for k,v in nodes.items()}
    trace=[];hooks=[]
    def after(name):
        def record(grad_inputs,grad_outputs):
            trace.append([name,values(grad_outputs),values(grad_inputs)])
        return record
    def recv(name):
        def record(g):
            trace.append([name,[g.item()],[]])
        return record
    for name,node in nodes.items(): hooks.append(node.register_hook(after(name)))
    hooks.extend([h.register_hook(recv('at_h')),x.register_hook(recv('at_x'))])
    if request=='backward':loss.backward();result=None
    else:result=t.autograd.grad(loss,h if request=='h' else x)[0].item()
    for handle in hooks:handle.remove()
    actual={k:g for k,g,_ in trace}
    assert actual['at_h']==[11.] and ('shared'in actual)==(request!='h')
    assert ('leaf'in actual)==(request=='backward')
    assert request=='h' or actual['at_x']==[44.]
    assert (x.grad is not None)==(request=='backward')
    assert result=={'x':44.,'h':11.,'backward':None}[request]
    return dict(request=request,reverse=reverse,nodes=table,loss=loss.item(),returned=result,
                x_grad=None if x.grad is None else x.grad.item(),trace=trace)

def options():
    rows=[]
    for op in ['cube','tanh']:
        for create in (False,True):
            for retain in (False,True):
                # Distinct graphs keep retries and higher derivatives from interfering.
                def new_graph():
                    x=t.tensor(.5,dtype=t.float64,requires_grad=True)
                    y=x**3 if op=='cube' else x.tanh()
                    gx=t.autograd.grad(y,x,create_graph=create,retain_graph=retain)[0]
                    return x,y,gx
                x,y,g=new_graph()
                try:again=t.autograd.grad(y,x)[0].item()
                except RuntimeError as err:
                    assert 'second time' in str(err);again='released'
                x,y,g=new_graph()
                try:outer=t.autograd.grad(g,x)[0].item()
                except RuntimeError as err:
                    if not create:
                        assert 'does not require grad' in str(err);outer='no_edge'
                    else:
                        assert 'second time' in str(err);outer='released'
                assert (again!='released')==retain
                assert (outer=='no_edge')==(not create)
                if op=='cube' and create:assert outer==3.
                rows.append(dict(op=op,create=create,retain=retain,g1=g.item(),again=again,second=outer))
    return rows

def alias():
    def bad_edit(policy):
        # A controlled bug: modifying a saved value OUTSIDE the hook body.
        def pack(q):
            if policy=='copy':return q.detach().clone()
            return q.detach(),q._version
        def unpack(saved):
            if policy=='copy':return saved
            q,v=saved
            if policy=='watch' and q._version!=v:raise RuntimeError('probe: version changed')
            return q
        x=t.tensor([2.,7.],dtype=t.float64,requires_grad=True)
        import contextlib
        context=contextlib.nullcontext() if policy=='native' else t.autograd.graph.saved_tensors_hooks(pack,unpack)
        with context:y=x[:1].square().sum()
        before=x._version
        with t.no_grad():x[0].add_(1)
        try:
            grad=t.autograd.grad(y,x)[0].tolist()
        except RuntimeError as e:
            assert 'inplace' in str(e) or 'version changed' in str(e)
            grad=str(e).split(':')[0]
        return dict(version=[before,x._version],loss=y.item(),grad=grad)
    r={k:bad_edit(k) for k in ('native','unsafe','watch','copy')}
    assert isinstance(r['native']['grad'],str) and r['watch']['grad']=='probe'
    assert r['unsafe']['grad']==[6.,0.] and r['copy']['grad']==[4.,0.]
    return r

class Bad(t.autograd.Function):
    @staticmethod
    def forward(ctx,x):
        y=x.tanh()
        ctx.save_for_backward(y.detach())
        return y
    @staticmethod
    def backward(ctx,grad):
        y,=ctx.saved_tensors
        return grad*(1-y*y)

class Good(t.autograd.Function):
    @staticmethod
    def forward(ctx,x):
        y=x.tanh()
        ctx.save_for_backward(y)   # return the same output, with its autograd history
        return y
    @staticmethod
    def backward(ctx,grad):
        y,=ctx.saved_tensors
        return grad*(1-y*y)

def activation():
    out={}
    for name,fn in [('native',t.tanh),('bad',Bad.apply),('good',Good.apply)]:
        target=math.atanh(.5)
        x=t.tensor(1.,dtype=t.double,requires_grad=True)
        w=t.tensor(target,dtype=t.double,requires_grad=True)
        def slope(a):
            return t.autograd.grad(fn(a*x),x,create_graph=True)[0]
        y=fn(w*x);ux=slope(w);dw=t.autograd.grad(ux,w)[0]
        eps=1e-5
        fd=(slope(w+eps)-slope(w-eps))/(2*eps)
        check=t.autograd.gradcheck(fn,(w,),raise_exception=False)
        nested=t.autograd.gradgradcheck(fn,(w,),grad_outputs=t.tensor(1.,dtype=t.double,requires_grad=True),raise_exception=False)
        assert check and nested==(name!='bad')
        assert (abs((fd-dw).item())<1e-8)==nested
        out[name]=dict(value=y.item(),ux=ux.item(),dw=dw.item(),fd=fd.item(),first=check,second=nested)
    g=t.tensor(2.,dtype=t.double,requires_grad=True);y=t.tensor(.5,dtype=t.double,requires_grad=True)
    z=t.ops.aten.tanh_backward.default(g,y)
    dg,dy=t.autograd.grad(z,(g,y),t.tensor(3.,dtype=t.double))
    out['local']=[z.item(),dg.item(),dy.item()]
    assert out['local']==[1.5,2.25,-6.]
    return out

def coupled():
    x=t.tensor([1.,3.],dtype=t.double,requires_grad=True)
    def f(z):return z.square()-z.square().mean()
    y=f(x)
    jac=t.autograd.functional.jacobian(f,x)
    vjp=t.autograd.grad(y.sum(),x)[0]
    per=t.func.vmap(t.func.grad(f))(x)
    assert jac.diag().tolist()==[1.,3.] and not vjp.any() and not per.any()
    return dict(J=jac.tolist(),sum_grad=vjp.tolist(),single_grad=per.tolist())

def energy():
    out=[]
    for kind in ('energy','force','train_force','direct'):
        x=t.tensor([[0.,0.],[3.,4.]],dtype=t.double,requires_grad=kind in ('force','train_force'))
        k=t.tensor(2.,dtype=t.double,requires_grad=kind in ('train_force','direct'))
        r=t.linalg.vector_norm(x[1]-x[0])
        u=.5*k*(r-4)**2
        f=None;dk=None
        if kind in ('force','train_force'):
            f=-t.autograd.grad(u,x,create_graph=kind=='train_force')[0][1]
            if kind=='train_force':
                loss=.5*(f+t.tensor([.6,.8],dtype=t.double)).square().sum()
                dk=t.autograd.grad(loss,k)[0].item()
        elif kind=='direct':dk=t.autograd.grad(u,k)[0].item()
        out.append([kind,u.item(),u.requires_grad,None if f is None else f.tolist(),dk])
    assert abs(out[2][-1]-1)<1e-12 and out[-1][-1]==.5
    return out
def small():
    return dict(diamond=[diamond(q)for q in ('backward','x','h')]+[diamond('backward',True)],
                options=options(),alias=alias(),activation=activation(),coupled=coupled(),requests=energy())
if __name__=='__main__':
    import json
    print(json.dumps(small()))
