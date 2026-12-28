"""Forward, backward and end-to-end. Every public candidate returns an owned output."""
from device import *

class SortedSum(t.autograd.Function):
    @staticmethod
    def forward(ctx,x,dst,op):
        ctx.save_for_backward(dst)
        return op.fresh(x.detach())
    @staticmethod
    def backward(ctx,dy):
        (dst,)=ctx.saved_tensors
        return dy.index_select(0,dst),None,None

def framework(args,name,dev,copies):
    x,d,h=args
    lengths=t.tensor(PATTERNS[name],device=dev).repeat(copies)
    offsets=t.cat((lengths.new_zeros(1),lengths.cumsum(0)))
    return {
        'row':lambda a:a.new_zeros((copies*N,F)).index_add_(0,d,a),
        'view':lambda a:a.new_zeros((copies*N,F)).scatter_add_(0,d[:,None].expand_as(a),a),
        'lengths':lambda a:t.segment_reduce(a,'sum',lengths=lengths),
        'offsets':lambda a:t.segment_reduce(a,'sum',offsets=offsets)}
def runone(meta,name,copies,dev,wait,lib,seed,strict=False):
    host=make(name,copies)
    ref=reference(host)
    args=tuple(v.to(dev) for v in host)
    x,d,h=args
    ops=framework(args,name,dev,copies)
    bounds={}
    if lib is not None and not strict:
        for kind in ('cycle','whole','cut32','cut35'):
            block=bounds[kind]=Bound(lib,name,kind,x,copies)
            ops[kind]=lambda z,b=block:SortedSum.apply(z,d,b)
    out=dict(copies=copies,inputs=[digest(v)for v in host],outputs=[digest(v)for v in ref],strict=strict)
    if strict and lib is not None:
        # No silent opt-in of a custom op to the framework's deterministic policy.
        out['excluded']='unregistered custom launch, external policy not covered'
    def training(fn,g):
        y=fn(g)
        return y,t.autograd.grad(y,g,h)[0]
    g=x.detach().requires_grad_()
    forward={k:(lambda f=fn:f(x)) for k,fn in ops.items()}
    full={k:(lambda f=fn:training(f,g)) for k,fn in ops.items()}
    backward={}
    for k,f in ops.items():
        y=f(g);wait()
        check(y,ref[0])
        backward[k]=lambda frozen=y:t.autograd.grad(frozen,g,h,retain_graph=True)[0]
        check(backward[k](),ref[1]);check(full[k](),ref)
        if k in bounds:
            # A second launch must leave the first result intact.
            v=f(-x);wait();check(v,-ref[0]);check(y,ref[0])
            assert y.data_ptr()!=v.data_ptr()
    out['times']={}
    for i,(op,jobs)in enumerate([('infer',forward),('back',backward),('train',full)]):
        a=out['times'][op]=timing(jobs,wait,seed+i,n=25 if lib else 15)
        print(name,copies,strict,op,{k:round(v,2)for k,v in a['median'].items()},flush=True)
    for k,f in full.items():check(f(),ref)
    return out,forward,full

def run(folder,seed,npu,build=None):
    root=Path(folder).resolve();root.mkdir()
    dev,wait,meta=setup(npu)
    lib=library(build)if npu else None
    r=dict(about=meta,seed=seed,examples={},trace={})
    tags=[(name,c)for name in PATTERNS for c in (1,16,512)]
    if seed%2==0:tags.reverse()
    capture={}
    for i,(name,c)in enumerate(tags):
        k=f'{name}_{c}'
        a,fw,train=runone(meta,name,c,dev,wait,lib,seed+3*i)
        r['examples'][k]=a;save(root/(k+'.json'),a)
        if lib and name=='skew'and c in [1,512]:
            capture.update({k+'_'+label+'_'+q:fn for label,jobs in [('fw',fw),('train',train)] for q,fn in jobs.items()})
    if lib:r['trace']['ordinary']=profile(capture,root/'ordinary',n=5,seed=seed)
    prev=t.are_deterministic_algorithms_enabled()
    try:
        t.use_deterministic_algorithms(True)
        a,fw,train=runone(meta,'skew',512,dev,wait,lib,seed+50,True)
        r['examples']['strict']=a
        if lib:r['trace']['strict']=profile(train,root/'strict',n=5,seed=seed)
    finally:t.use_deterministic_algorithms(prev)
    save(root/'bench.json',r)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),len(sys.argv)>3,sys.argv[3]if len(sys.argv)>3 else None)
