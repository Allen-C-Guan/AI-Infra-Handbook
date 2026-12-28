"""Reproduce the second volume's two-step decision on CPU. Execute from the volume tree."""
import sys,os,json,hashlib,math
from pathlib import Path
from fractions import Fraction
import torch as t
from reference import certify,INPUT
from torch.utils._python_dispatch import TorchDispatchMode
from torch.fx.experimental.proxy_tensor import make_fx
from torch._functorch.aot_autograd import aot_function
from functorch.compile import make_boxed_func

lab=Path(__file__).resolve().parents[2]/'ch10/lab'
sys.path.insert(0,str(lab))
import rows
assert Path(rows.__file__).resolve()==lab/'rows.py'
ids=t.tensor([0,2,2])
ptr=t.tensor([0,1,1,3,3])
types={'composition':rows.composite,'correct':rows.correct,'cut':rows.cut,'native':rows.native}
def setup():
    q=t.tensor([[float(x)]for x in INPUT],dtype=t.double,requires_grad=True)
    rows.checked(q,ptr)
    assert t.equal(rows.owners(ptr,len(q)),ids)
    return q
def scalar(z):return t.tensor(z,dtype=t.double,requires_grad=True)
def loss(fn,q,a):
    return fn(q*a,ptr).square().sum()/2
def predict(fn):
    q=setup();a=scalar(1.)
    with t.inference_mode():
        e=loss(fn,q,a)
    energy=e.item()
    try:t.autograd.grad(e,q)
    except RuntimeError as err:failure=str(err).splitlines()[0]
    else:raise AssertionError
    with t.enable_grad():
        f=-t.autograd.grad(loss(fn,q,a),q)[0]
    return dict(energy=energy,inference_grad=e.requires_grad,failure=failure,
                force=f.flatten().tolist(),force_grad=f.requires_grad)
class Events(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.log=[];self.phase='entry'
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        result=func(*args,**(kwargs or {}))
        self.log.append([self.phase,str(func)])
        return result

def evaluate(fn,h,*,shared=False,detach=False,create=True,observe=False):
    start=q=setup()
    x=scalar(1.)
    w=(x,x if shared else scalar(1.))
    values=[];frames=[];forces=[]
    mode=Events()
    saved=[];reads=[]
    def pack(v):
        i=len(saved)
        saved.append([mode.phase,list(v.shape),str(v.dtype),v.nbytes])
        return i,v.detach()
    def unpack(pair):
        i,v=pair
        reads.append([mode.phase,i])
        return v
    from contextlib import ExitStack
    with ExitStack()as stack:
        if observe:
            stack.enter_context(mode)
            stack.enter_context(t.autograd.graph.saved_tensors_hooks(pack,unpack))
        for i,a in enumerate(w):
            if i and detach:q=q.detach().requires_grad_()
            mode.phase='energy'+str(i)
            energy=loss(fn,q,a)
            mode.phase='force'+str(i)
            f=-t.autograd.grad(energy,q,create_graph=create)[0]
            mode.phase='update'+str(i)
            q=q+h*f
            frames.append(q);values.append(energy);forces.append(f)
        mode.phase='readout'
        value=q[1,0]
        ask=(x,)if shared else (*w,frames[0],start)
        mode.phase='train'
        try:
            grads=t.autograd.grad(value,ask,allow_unused=True)
            error=None
        except RuntimeError as err:
            error=str(err).splitlines()[0]
            grads=()
    def dump(z):
        if z is None:return None
        return z.item() if z.ndim==0 else z.flatten().tolist()
    return dict(values=[[dump(e),dump(f),dump(y)]for e,f,y in zip(values,forces,frames)],
        readout=value.item(),grad=[dump(g)for g in grads],error=error,ops=mode.log,saved=saved,reads=reads)

def score(q,w,idx,h):
    def energy(x,a):
        y=x.new_zeros((4,1)).index_add(0,idx,a*x)
        return y.square().sum()/2
    for i in range(2):
        q=q-h*t.func.grad(energy,argnums=0)(q,w[i])
    return q[1,0]
def manual(q,w,idx,h):
    # Only for the given quadratic energy, with a fixed owner per input.
    for i in range(2):
        a=w[i]
        y=q.new_zeros((4,1)).index_add(0,idx,a*q)
        q=q-h*(a*y.index_select(0,idx))
    return q[1,0]

def identity():
    order=t.tensor([0,2,1])
    q=setup().detach();a=scalar(1.);h=1/3
    rows.checked(q,ptr)
    def run(z):
        stages=[]
        for _ in range(2):
            e=loss(rows.composite,z,a)
            force=-t.autograd.grad(e,z,create_graph=True)[0]
            z=z+h*force;stages.append([e.item(),force.flatten().tolist()])
        return z,stages
    x,s=run(q.clone().requires_grad_())
    y,u=run(q.index_select(0,order).requires_grad_())
    assert s==u and t.equal(x,y.index_select(0,order.argsort()))
    g=t.autograd.grad(x[1,0],a)[0];bad=t.autograd.grad(y[1,0],a)[0]
    t.testing.assert_close(g,bad)
    return dict(order=order.tolist(),same=s,correct=x[1,0].item(),wrong=y[1,0].item(),
        restored=y[order.argsort()[1],0].item(),gradient=[g.item(),bad.item()])
def compile_one(h):
    x=setup();w=t.ones(2,dtype=t.double,requires_grad=True)
    def objective(z,coeff,idx):return score(z,coeff,idx,h)
    result={}
    def collect(stage):
        def factory(gm,_):
            result[stage]=dict(code=gm.code,functions=[str(n.target)for n in gm.graph.nodes if n.op=='call_function'])
            return make_boxed_func(gm.forward)
        return factory
    fn=aot_function(objective,fw_compiler=collect('front'),bw_compiler=collect('back'))
    r=fn(x,w,ids)
    g,z=t.autograd.grad(r,(w,x))
    combined=t.func.grad_and_value(objective,argnums=(0,1))
    exported=make_fx(combined)(x.detach(),w.detach(),ids)
    (dx,dw),v=exported(x.detach(),w.detach(),ids)
    for l,r0 in ((r,v),(g,dw),(z,dx)):t.testing.assert_close(l,r0,rtol=0,atol=1e-13)
    alt=make_fx(t.func.grad_and_value(lambda q,w,i:manual(q,w,i,h),argnums=(0,1)))(x.detach(),w.detach(),ids)
    (other_x,other_w),other_val=alt(x.detach(),w.detach(),ids)
    for l,r0 in ((r,other_val),(g,other_w),(z,other_x)):t.testing.assert_close(l,r0,rtol=0,atol=1e-13)
    result.update(explicit=alt.code,explicit_ops=[str(n.target)for n in alt.graph.nodes if n.op=='call_function'])
    result.update(fx=exported.code,fx_ops=[str(n.target)for n in exported.graph.nodes if n.op=='call_function'],
                readout=r.item(),dx=z.flatten().tolist(),grad=g.tolist())
    return result

def compare(got,ref):
    if isinstance(ref,list):
        assert len(got)==len(ref)
        for a,b in zip(got,ref):compare(a,b)
    elif ref is None:assert got is None
    else:assert math.isclose(got,float(Fraction(ref)),rel_tol=1e-13,abs_tol=1e-13),(got,ref)
def study(n):
    h=1/n;ref=certify(Fraction(1,n))
    records={}
    for key in [*types,'detach','no_graph']:
        fn=types.get(key,rows.composite)
        kw=dict(detach=key=='detach',create=key!='no_graph')
        split=evaluate(fn,h,**kw)
        shared=evaluate(fn,h,shared=True,**kw)
        observe=evaluate(fn,h,observe=True,**kw)
        assert observe['grad']==split['grad'] and observe['error']==split['error']
        for r in (split,shared,observe):
            compare(r['values'],ref['values'])
            compare(r['readout'],ref['readout'])
        if key=='native':assert '_segment_reduce_backward' in split['error']
        elif key=='no_graph':assert split['grad'][:2]==[None,None] and shared['grad']==[None]
        else:
            expect=ref[{'cut':'stopped','detach':'step_cut'}.get(key,'part')]
            if key=='detach':expect=[None,expect[1]]
            compare(split['grad'][:2],expect)
            compare(shared['grad'][0],str(sum(Fraction(x) for x in expect if x)))
            if key in ('composition','correct'):compare(split['grad'][2:],[ref['middle'],ref['initial']])
        records[key]=dict(observed=observe,shared=shared['grad'],shared_error=shared['error'])
    compiled=compile_one(h)
    compare(compiled['readout'],ref['readout']);compare(compiled['grad'],ref['part']);compare(compiled['dx'],ref['initial'])
    return dict(reference=ref,paths=records,compiled=compiled)
def main(path):
    t.set_num_threads(1)
    output=dict(torch=t.__version__,code_hash=hashlib.sha256((lab/'rows.py').read_bytes()).hexdigest(),
                ids=ids.tolist(),ptr=ptr.tolist(),identity=identity(),predict={k:predict(v) for k,v in types.items()})
    for n in (3,4):
        d=study(n);output[str(n)]=d
        for k,v in d['paths'].items():
            print(n,k,v['observed']['grad'][:2],v['shared'],v['shared_error'])
    with path.open('x')as f:json.dump(output,f,allow_nan=False,indent=1)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    main(Path(sys.argv[1]))
