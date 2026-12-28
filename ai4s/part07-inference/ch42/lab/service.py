"""Three independent contracts for the same fixed two-point field."""
from dataclasses import dataclass
import gc
import torch as t

@dataclass(frozen=True)
class Request:
    output:str
    steps:int=0
    external:bool=False
    replay:bool=False
    precision:str='fp32'
    layout:str='pairs'
def route(r,device,bridge=False):
    if r.output not in ('value','force','initial'):raise ValueError('unsupported output')
    if r.precision!='fp32'or r.layout!='pairs':raise ValueError('no implementation for layout or precision')
    if (r.output=='initial' and not 1<=r.steps<=16)or(r.output!='initial'and r.steps!=0):raise ValueError('wrong span')
    if r.external:
        if not bridge or r.output!='force' or device!='cpu' or r.replay:raise ValueError('no declared external pullback')
        return 'external-first'
    if r.replay:
        if r.output!='value'or device=='cpu':raise ValueError('uncaptured contract')
        return 'recorded-value'
    return r.output

def energy(x,k,indices):
    left,right=indices
    dist=x.index_select(1,right)-x.index_select(1,left)
    return (.5*k)*dist.square().flatten()
def inputs(dev,n=1,shift=0):
    x=t.tensor([[1.,3.+shift]],device=dev).repeat(n,1)
    k=t.tensor(2.,device=dev)
    edge=tuple(t.tensor([i],device=dev,dtype=t.int64) for i in range(2))
    return x,k,edge

def force(x,k,edge,build=False):
    e=energy(x,k,edge)
    dx,=t.autograd.grad(e.sum(),(x,),create_graph=build)
    return e,-dx
def initial(x,k,edge,steps,mode='full',watch=lambda:None):
    start=x
    for i in range(steps):
        _,f=force(x,k,edge,build=(mode!='flat'))
        x=x+f*.125
        if mode=='cut':x=x.detach().requires_grad_()
        watch()
    out=energy(x,k,edge)
    dx,=t.autograd.grad(out.sum(),(start,),allow_unused=(mode=='cut'))
    return out,dx
def execute(r,args,plan=None,external=None):
    value,weight,idx=args
    path=route(r,str(value.device),external is not None)
    if value.ndim!=2 or value.shape[1]!=2 or value.dtype!=t.float32 or not value.is_contiguous():
        raise ValueError('expected contiguous FP32 point pairs')
    if weight.ndim or weight.device!=value.device or weight.dtype!=value.dtype or len(idx)!=2:
        raise ValueError('wrong model contract')
    if any(v.device!=value.device or v.dtype!=t.int64 or v.shape!=(1,)for v in idx):
        raise ValueError('wrong endpoint indices')
    if path=='recorded-value':
        if plan is None:raise ValueError('missing recorded plan')
        return plan(args)
    if path=='value':
        with t.inference_mode():return energy(value,weight,idx),None
    with t.inference_mode(False):
        # The service treats the submitted positions as the start of a new graph.
        x=value.detach().clone().requires_grad_()
        w=weight.detach().clone() if weight.is_inference() else weight.detach()
        edge=tuple(z.clone() if z.is_inference()else z for z in idx)
        if path=='force':y,g=force(x,w,edge)
        elif path=='external-first':y,g=external(x,w,edge)
        else:y,g=initial(x,w,edge,r.steps)
        if g is None:raise RuntimeError('missing requested gradient')
        return y.detach(),g.detach()

def aslist(x):return x.detach().cpu().tolist() if x is not None else None
def modes(dev):
    x,w,idx=inputs(dev)
    results={}
    class Spring(t.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight=t.nn.Parameter(t.tensor(2.,device=dev))
        def forward(self,value):
            return energy(value,self.weight,idx)
    for name in ('train','eval','frozen','no','enable','inference','inner','outside'):
        m=Spring()
        m.train(name=='train')
        if name not in ('train','eval'):m.requires_grad_(False)
        k=m.weight
        with t.inference_mode()if name in ('inference','inner','outside')else t.no_grad()if name in ('no','enable')else t.enable_grad():
            raw=x.clone()
            with t.inference_mode(False)if name=='outside'else t.enable_grad()if name in ('enable','inner')else t.set_grad_enabled(t.is_grad_enabled()):
                q=raw.clone().requires_grad_()
                y=m(q)
                results[name]=[m.training,k.requires_grad,t.is_grad_enabled(),t.is_inference_mode_enabled(),
                               q.is_inference(),y.item(),y.requires_grad,type(y.grad_fn).__name__ if y.grad_fn else None]
    return results
def differences(x0=(1.,3.),h=1/256,steps=0):
    def run(x):
        a,b=x
        for _ in range(steps):
            g=2*(b-a)
            a,b=a+g/8,b-g/8
        return (b-a)**2
    return [(run([x+(h if i==j else 0)for j,x in enumerate(x0)])-
             run([x-(h if i==j else 0)for j,x in enumerate(x0)]))/(2*h)for i in range(2)]

def saved(dev,steps):
    count=[0,0,0];history=[]
    class Pack:
        def __init__(self,x):
            self.value=x.detach()
            count[0]+=1;count[1]=max(count[1],count[0]);count[2]+=1
        def __del__(self):count[0]-=1
    def observe():history.append(count[0])
    x,k,ids=inputs(dev)
    x.requires_grad_()
    with t.autograd.graph.saved_tensors_hooks(Pack,lambda a:a.value):
        y,g=initial(x,k,ids,steps,watch=observe)
    del y,g
    gc.collect()
    assert count[0]==0
    return dict(steps=steps,live=history,peak=count[1],created=count[2],after=count[0])
def verify(dev):
    args=inputs(dev);x,k,idx=args
    cases={}
    for mode in ('full','flat','cut'):
        y,g=initial(x.clone().requires_grad_(),k,idx,3,mode)
        cases[mode]=[aslist(y),aslist(g)]
    assert cases==dict(full=[[.0625],[[-.0625,.0625]]],flat=[[.0625],[[-.5,.5]]],cut=[[.0625],None])
    q=x.clone().requires_grad_()
    with t.no_grad():pre=q[:,1]-q[:,0]
    target=pre.requires_grad_()
    g,=t.autograd.grad(target.square().sum(),(q,),allow_unused=True)
    assert g is None
    missing=aslist(g)
    dispatch={}
    with t.inference_mode():
        raw=inputs(dev)
        for spec in (Request('value'),Request('force'),Request('initial',3)):
            y,g=execute(spec,raw)
            dispatch[spec.output]=[aslist(y),aslist(g)]
    assert dispatch['force']==[[4.],[[4.,-4.]]] and dispatch['initial']==cases['full']
    rejected=[]
    for r in (Request('force',replay=True),Request('initial',3,True),Request('initial'),Request('value',precision='fp16'),Request('force',layout='other')):
        try:execute(r,args)
        except ValueError as e:rejected.append(str(e))
        else:raise AssertionError()
    return dict(modes=modes(dev),cases=cases,received=dispatch,broken=missing,
                differences=[differences(steps=j) for j in (0,3)],rejected=rejected,
                lifetime=[saved(dev,n)for n in (1,3,6)])
