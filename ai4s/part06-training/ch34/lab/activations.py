"""Track the last reads of static edge data, a differentiable coordinate and pair activations."""
from ledger import *
from torch.utils.checkpoint import checkpoint
from contextlib import nullcontext
class Tape:
    def __init__(self):
        self.book=Ledger()
        self.trace=[]
        self.phase='forward'
    def pack(self,x):
        index=len(self.trace)
        self.trace.append(dict(save=self.phase,read=[],tensor=self.book.describe(x)))
        return (index,x.detach())
    def unpack(self,z):
        i,x=z
        self.trace[i]['read'].append(self.phase)
        return x
    def hooks(self):return t.autograd.graph.saved_tensors_hooks(self.pack,self.unpack)
def coordinate(dev,build):
    x=t.arange(1,9,dtype=t.float32,device=dev).div_(8).requires_grad_()
    w=t.tensor(.5,device=dev,requires_grad=True)
    tape=Tape()
    with tape.hooks():
        y=(w*x).pow(3)
        tape.phase='position'
        dx,=t.autograd.grad(y.sum(),x,create_graph=build)
        tape.phase='parameter'
        grad=None
        if dx.requires_grad:grad,=t.autograd.grad(dx.square().mean(),w)
    if build:
        expected=float(54*.5**5*((t.arange(1,9)/8)**4).mean())
        assert abs(float(grad)-expected)<1e-5
    return dict(dx=dx.detach().cpu().tolist(),grad=None if grad is None else float(grad),trace=tape.trace)
def edge(dev):
    raw=((t.arange(4096*16)%19).float()/16).view(4096,16).to(dev)
    w=t.ones(16,device=dev,requires_grad=True)
    tape=Tape()
    token=tape.book.describe(raw)
    with tape.hooks():
        gain=(raw*w).sum()
        tape.phase='parameter'
        dw,=t.autograd.grad(gain,w)
    assert t.equal(dw.cpu(),raw.cpu().sum(0))
    assert any(z['tensor']['token']==token['token']and z['read']==['parameter']for z in tape.trace)
    return dict(source=token,requires_grad=raw.requires_grad,trace=tape.trace,gradient=stamp(dw))
def pair_inputs(n,dev,seed):
    rng=t.Generator().manual_seed(seed)
    u=t.randint(-3,4,(n,32),generator=rng).float()/8
    w=t.eye(32)*.5
    return u.to(dev),w.to(dev)
def task(inputs,mode,tape=None):
    x,w=(v.detach().requires_grad_() for v in inputs)
    n=x.shape[0]
    def tile(a,b):
        sim=a@b.T
        return sim.relu().square().sum()
    def module(a,b):
        if mode in ('recompute','tiles'):
            return checkpoint(tile,a,b,use_reentrant=False,preserve_rng_state=False)
        return tile(a,b)
    with tape.hooks()if tape else nullcontext():
        u=x@w
        loss=sum(module(a,u)for a in u.split(256 if mode in ('split','tiles')else n,dim=0))/(n*n)
        if tape:tape.phase='backward'
        grad=t.autograd.grad(loss,(x,w))
    return (loss.detach(),*grad)
def audit(data,dev,seed):
    sync=(lambda:None) if dev=='cpu' else t.npu.synchronize
    ref=task(tuple(x.double().cpu()for x in data),'full')
    jobs={k:(lambda n=k:task(data,n))for k in ['full','split','recompute','tiles']}
    result={}
    for name,fn in jobs.items():
        tape=Tape()
        check=task(data,name,tape)
        storage=tape.book.snapshot({'x':data[0],'w':data[1]})
        touched={e['tensor']['token']:e['tensor']['capacity']for e in tape.trace}
        result[name]=dict(trace=tape.trace,base=storage,unique=sum(touched.values()))
        # Measure again without saved-tensor hooks.
        sync()
        if dev!='cpu':t.npu.reset_peak_memory_stats()
        before=counters(dev)
        y=fn();sync();after=counters(dev)
        result[name].update(before=before,after=after,values=[stamp(v)for v in y])
        errors=[]
        for a,b,c in zip(y,ref,check,strict=True):
            assert t.isfinite(a).all()
            t.testing.assert_close(a,c,rtol=2e-5,atol=2e-6)
            err=float((a.cpu().double()-b).abs().max());errors.append(err)
            assert err<3e-5,err
        result[name]['error']=errors
        del y,check
    order=[];rng=random.Random(seed)
    samples={k:[]for k in jobs}
    for j in range(-3,11):
        names=list(jobs);rng.shuffle(names)
        if j>=0:order.append(names.copy())
        for k in names:
            sync();a=time.perf_counter_ns();out=jobs[k]();b=time.perf_counter_ns();sync();z=time.perf_counter_ns()
            if j>=0:samples[k].append([(b-a)/1e3,(z-a)/1e3])
            del out
    return dict(n=len(data[0]),result=result,order=order,samples=samples)
def run(dev,seed):
    t.set_num_threads(1)
    return dict(seed=seed,coordinate=[coordinate(dev,q) for q in (False,True)],edge=edge(dev),
         cases={str(n):audit(pair_inputs(n,dev,seed+n),dev,seed)for n in [512,2048]})
if __name__=='__main__':
    dev='cpu'
    if '--npu' in sys.argv:
        import torch_npu
        t.npu.set_device(0);t.npu.matmul.allow_hf32=False;dev='npu:0'
    save(sys.argv[1],run(dev,int(sys.argv[2])))
