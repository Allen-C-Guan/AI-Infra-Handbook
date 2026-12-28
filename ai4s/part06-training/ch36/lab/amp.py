"""Observe autocast at the Python boundary, the dispatcher, the AD tape and the device."""
from world import *
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves
import torch.nn.functional as F
class Trace(TorchDispatchMode):
    def __init__(self):
        self.log=[];self.phase='forward'
    def __torch_dispatch__(self,fn,types,args=(),kwargs=None):
        out=fn(*args,**(kwargs or {}))
        meta=lambda values:[[kind(v.dtype),list(v.shape)] for v in tree_leaves(values)if t.is_tensor(v)]
        self.log.append([self.phase,str(fn),meta((args,kwargs)),meta(out)])
        return out
modes=['float','autohalf','autobf16','half','bf16']
def raw(seed):
    rng=t.Generator().manual_seed(seed)
    return tuple(t.randn(*shape,generator=rng)/scale for shape,scale in [((32,128),4),((128,96),8),((96,),32),((32,96),1)])
def enter(device,mode):
    if mode in ('autohalf','autobf16'):
        return t.autocast(device.split(':')[0],dtype=t.bfloat16 if mode=='autobf16'else t.float16)
    return contextlib.nullcontext()
def inputs(values,dev,mode):
    dtype=types.get(mode,t.float32)
    return tuple(x.to(device=dev,dtype=dtype).detach().requires_grad_(i!=3)for i,x in enumerate(values))
def task(buffers,dev,mode,trace=None):
    x,w,b,u=buffers
    with enter(dev,mode):
        y=x@w
        z=y+b
        h=F.layer_norm(y,(96,))
        a=F.softmax(y,dim=-1)
        total=y.sum(dim=-1)
        force=y.sum(dim=-1,dtype=y.dtype)
        out=z+h+a
        loss=(out.float()*u.float()).mean()
    if trace is not None:trace.phase='backward'
    grads=t.autograd.grad(loss,(x,w,b))
    return dict(mm=y,add=z,norm=h,prob=a,reduce=total,explicit=force,out=out,loss=loss,dx=grads[0],dw=grads[1],db=grads[2])
def interesting(v):
    return dict(dtype=kind(v.dtype),shape=list(v.shape),stamp=stamp(v))
def graph(v,ref):
    return {k:dict(**interesting(x),error=error(x,ref[k]))for k,x in v.items()}
def gold(values):
    x,w,b,u=[x.double().requires_grad_(i!=3)for i,x in enumerate(values)]
    y=x@w
    z=y+b
    h=F.layer_norm(y,(96,))
    a=F.softmax(y,dim=-1)
    out=z+h+a
    loss=(out*u).mean()
    dx,dw,db=t.autograd.grad(loss,(x,w,b))
    return dict(mm=y,add=z,norm=h,prob=a,reduce=y.sum(-1),explicit=y.sum(-1),out=out,loss=loss,dx=dx,dw=dw,db=db)
def inspect(dev,seed):
    data=raw(seed)
    ref=gold(data);results={}
    for mode in modes[:5]:
        args=inputs(data,dev,mode)
        v=task(args,dev,mode)
        trace=Trace()
        with trace:w=task(args,dev,mode,trace)
        for key in v:t.testing.assert_close(v[key],w[key],rtol=2e-4,atol=1e-5)
        rr=graph(v,ref)
        dt=v['mm'].dtype
        x0,w0=data[:2]
        promotion=x0.to(dt).double()@w0.to(dt).double()
        rr['mm']['rounded_reference_error']=error(v['mm'],promotion)
        rr['mm']['operands_only']=error(promotion,ref['mm'])
        results[mode]=dict(call=[kind(x.dtype)for x in args],graph=rr,trace=trace.log)
    return results
def dot(dev,seed):
    g=t.Generator().manual_seed(seed)
    a=t.randn(128,512,generator=g)/8
    b=t.randn(512,64,generator=g)/8
    ref=a.double()@b.double()
    d={}
    prefs=[False,True,False] if dev!='cpu'else [False]
    for r,flag in enumerate(prefs):
        if dev!='cpu':
            sync(dev);t.npu.matmul.allow_hf32=flag
            assert t.npu.matmul.allow_hf32==flag
        item={}
        for k,dtype in types.items():
            x,y=a.to(dev,dtype),b.to(dev,dtype)
            z=x@y
            low=a.to(dtype).double()@b.to(dtype).double()
            item[k]=dict(stamp=stamp(z),error=error(z,ref),after_cast=error(z,low),
                 ideal_round=error(z,low.to(dtype)),input_error=error(low,ref))
        d[str(r)]=dict(flag=flag,cube=str(t.npu.matmul.cube_math_type)if dev!='cpu'else None,stats=item)
    return d
def reduce(dev):
    rows={}
    old=t.are_deterministic_algorithms_enabled()
    try:
        for turn in (False,True):
            t.use_deterministic_algorithms(turn)
            for name,dtype in types.items():
                n=2048 if name=='half'else 256 if name=='bf16'else 2**24
                v=t.tensor([n,1,-n,1],device=dev,dtype=dtype)
                x=v.repeat(1024)
                for rev in (False,True):
                    y=x.flip(0)if rev else x
                    rows[f'{turn}/{name}/{rev}']=[float(y.sum().cpu()),float(y.sum(dtype=t.float32).cpu()),float(y.reshape(-1,2).sum(-1).sum().cpu())]
    finally:t.use_deterministic_algorithms(old)
    return rows
def run(dev,seed):
    return dict(dot=dot(dev,seed),ops=inspect(dev,seed),reduce=reduce(dev))
if __name__=='__main__':
    dev=select('--npu'in sys.argv)
    save(sys.argv[1],run(dev,int(sys.argv[2])))
