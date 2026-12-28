"""Static repeated pattern. Compare fresh outputs, gradients, and a dense alternative, including setup."""
from device import *
class Update(t.autograd.Function):
    @staticmethod
    def forward(ctx,v,idx,op,rotate):
        ctx.save_for_backward(idx)
        return op.fresh(v.detach(),rotate=rotate)
    @staticmethod
    def backward(ctx,d):
        (idx,)=ctx.saved_tensors
        return d.index_select(0,idx),None,None,None
def matrix(name):
    a=t.zeros(N,E,dtype=t.float32)
    a[t.tensor(np.repeat(np.arange(N),PATTERNS[name])),t.arange(E)]=1
    return a
def one(lib,dev,wait,name,copies,seed):
    data=make(name,copies)
    x,j,h=(v.to(dev)for v in data)
    ref=reference(data)
    g=x.detach().requires_grad_()
    a=matrix(name).to(dev)
    ix=j[:,None].expand_as(x)
    m=Bound(lib,name,'cycle',x,copies)
    cut=Bound(lib,name,'cut32',x,copies)
    def dense(v):return (a@v.reshape(copies,E,F)).reshape(-1,F)
    def view(v):return v.new_zeros((copies*N,F)).scatter_add_(0,ix,v)
    def row(v):return v.new_zeros((copies*N,F)).index_add_(0,j,v)
    paths={'cycle':lambda v:Update.apply(v,j,m,False),'rotate':lambda v:Update.apply(v,j,m,True),
           'split':lambda v:Update.apply(v,j,cut,False),'view':view,'row':row,'dense':dense}
    def train(fn):
        y=fn(g)
        return y,t.autograd.grad(y,g,h)[0]
    for k,f in paths.items():
        y=f(x);z=f(-x);wait()
        check(y,ref[0]);check(z,-ref[0])
        assert y.data_ptr()!=z.data_ptr()
        check(train(f),ref)
    def fresh(f):
        first=f(x);second=f(-x)
        return first,second
    clocks={}
    for i,kind in enumerate(['infer','train','two']):
        if kind=='infer':jobs={k:lambda f=f:f(x) for k,f in paths.items()}
        if kind=='train':jobs={k:lambda f=f:train(f) for k,f in paths.items()}
        if kind=='two':jobs={k:lambda f=f:fresh(f) for k,f in paths.items()}
        u=clocks[kind]=timing(jobs,wait,seed+i,41)
        print('DECIDE',name,copies,kind,u['median'],flush=True)
    def from_scratch(kind):
        if kind=='dense':return (matrix(name).to(dev)@x.reshape(copies,E,F)).reshape(-1,F)
        if kind=='view':
            dest=t.tensor(np.repeat(np.arange(N),PATTERNS[name]),device=dev)
            full=(dest+t.arange(copies,device=dev)[:,None]*N).reshape(-1)
            return x.new_zeros((copies*N,F)).scatter_add_(0,full[:,None].expand_as(x),x)
        op=Bound(lib,name,'cycle',x,copies)
        return op.fresh(x,rotate=True),op
    jobs={k:lambda k=k:from_scratch(k)for k in ('dense','view','rotate')}
    for k,f in jobs.items():
        v=f();wait();check(v[0]if k=='rotate'else v,ref[0])
    clocks['new']=timing(jobs,wait,seed+3,31)
    # The counterexample is not timed. Even a zero coefficient can spread a NaN.
    bad=x.clone();bad[0,0]=float('nan');wait()
    masks={}
    for k,f in paths.items():
        v=f(bad);wait()
        masks[k]=t.isnan(v[:N,0].cpu()).nonzero().flatten().tolist()
    print('NAN',name,copies,masks,flush=True)
    return dict(expected=[digest(v)for v in ref],clocks=clocks,nan=masks,matrix=digest(a)),{
        kind+'_'+k:(lambda f=f,s=kind:train(f)if s=='train' else f(x))for kind in ('train','infer')for k,f in paths.items()}
def main(folder,seed,build):
    root=Path(folder).resolve();root.mkdir()
    dev,wait,meta=setup(True);lib=library(build)
    z=dict(about=meta,seed=seed,cases={})
    tests=[(n,c)for n in PATTERNS for c in (1,512,2048)]
    if seed%2==0:tests.reverse()
    for i,(n,c) in enumerate(tests):
        data,jobs=one(lib,dev,wait,n,c,seed+4*i)
        z['cases'][f'{n}_{c}']=data
        if (n,c)==('skew',2048):trace=jobs
    z['profile']=profile(trace,root/'raw',7,seed)
    save(root/'decide.json',z)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),sys.argv[3])
