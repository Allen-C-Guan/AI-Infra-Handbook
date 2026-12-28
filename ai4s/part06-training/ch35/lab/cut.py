"""Same discrete three-step processor, different checkpoint and AOT graph boundaries."""
from world import *
from torch.utils.checkpoint import checkpoint,CheckpointPolicy,create_selective_checkpoint_contexts
from torch.utils._python_dispatch import TorchDispatchMode
from collections import Counter
import contextlib
def inputs(dev):
    x=(t.arange(48).view(6,8)%13-6)/16
    w=(t.arange(64).view(8,8)%9-4)/16
    return x.to(dev).requires_grad_(),w.to(dev).requires_grad_()
def step(x,w):
    return x+((x@w).sin().tanh())/8
def three(x,w):
    for _ in range(3):x=step(x,w)
    return x
def target(x,w):return three(x,w).square().sum()/2

class Executed(TorchDispatchMode):
    def __init__(self):self.ops=[]
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        ans=func(*args,**(kwargs or {}))
        if isinstance(ans,t.Tensor):self.ops.append([str(func),list(ans.shape)])
        return ans
def probe(dev,kind,mark=lambda:None,record=True):
    x,w=inputs(dev)
    decisions=[]
    def policy(ctx,op,*args,**kw):
        keep=op==t.ops.aten.mm.default or (kind=='both' and op==t.ops.aten.matmul.default)
        if record:decisions.append(['replay'if ctx.is_recompute else 'first',str(op),keep])
        return CheckpointPolicy.MUST_SAVE if keep else CheckpointPolicy.PREFER_RECOMPUTE
    def wrap(fn,x,w):
        options={'context_fn':lambda:create_selective_checkpoint_contexts(policy)}if kind in ('selective','both')else {}
        return checkpoint(fn,x,w,use_reentrant=False,preserve_rng_state=False,**options)
    f=Executed();b=Executed()
    with f if record else contextlib.nullcontext():
        if kind=='step':
            y=x
            for _ in range(3):y=wrap(step,y,w)
        elif kind=='plain':y=three(x,w)
        else:y=wrap(three,x,w)
        loss=y.square().sum()/2
    mark()
    with b if record else contextlib.nullcontext():dx,dw=t.autograd.grad(loss,(x,w))
    if not record:return loss.detach(),dx,dw
    return dict(forward=f.ops,backward=b.ops,policy=decisions,
                values=[v.detach().cpu().tolist()for v in (loss,dx,dw)])
def aot(kind):
    from torch._dynamo.backends.common import aot_autograd
    from torch._functorch.aot_autograd import make_boxed_func
    from torch._functorch.partitioners import default_partition,min_cut_rematerialization_partition
    from torch._functorch import config as settings
    t._dynamo.reset()
    d=dict(kind=kind)
    def part(gm,example,**kwargs):
        d['public']=kwargs['num_fwd_outputs']
        with settings.patch(activation_memory_budget=0. if kind=='zero'else 1.):
            fn=default_partition if kind=='default'else min_cut_rematerialization_partition
            return fn(gm,example,**kwargs)
    def compiler(tag):
        def box(gm,example):
            d[tag]=[[v.name,str(v.target),[q.name for q in v.all_input_nodes]] for v in gm.graph.nodes if v.op=='call_function']
            def run(*args):
                v=gm(*args)
                d[tag+'_shape']=[list(a.shape)if t.is_tensor(a)else None for a in v]
                return v
            return make_boxed_func(run)
        return box
    be=aot_autograd(fw_compiler=compiler('forward'),bw_compiler=compiler('backward'),partition_fn=part)
    fn=t.compile(target,backend=be,fullgraph=True,dynamic=False)
    x,w=inputs('cpu')
    y=fn(x,w)
    dx,dw=t.autograd.grad(y,(x,w))
    d['values']=[v.detach().tolist()for v in (y,dx,dw)]
    return d
def run(dev):
    r={k:probe(dev,k) for k in ('plain','step','region','selective','both')}
    if dev=='cpu':
        for key in ('default','cut','zero'):r[key]=aot(key)
    for value in r.values():
        for a,b in zip(value['values'],r['plain']['values'],strict=True):
            t.testing.assert_close(t.tensor(a),t.tensor(b),rtol=3e-5,atol=2e-6)
    return r
if __name__=='__main__':
    dev='cpu'
    if '--npu'in sys.argv:
        import torch_npu
        t.npu.set_device(0);dev='npu:0';t.npu.matmul.allow_hf32=False
    save(sys.argv[1],run(dev))
