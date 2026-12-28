"""Price a trusted row layout, an unsorted stream, and a recurring permutation separately."""
from bench import *

class Direct(t.autograd.Function):
    @staticmethod
    def forward(ctx,x,d,p,bound,rotate):
        ctx.save_for_backward(d)
        return bound.fresh(x.index_select(0,p).detach(),rotate=rotate)
    @staticmethod
    def backward(ctx,dy):
        (original,)=ctx.saved_tensors
        return dy.index_select(0,original),None,None,None,None

def make_jobs(lib,name,copies,dev,wait):
    # Here the host knows the per-row lengths before the permuted edges arrive.
    host=make(name,copies,shuffled=True);expected=reference(host)
    x,d,h=(z.to(dev)for z in host)
    p=d.argsort(stable=True)
    ordered=d.index_select(0,p)
    check(ordered,make(name,copies)[1])
    m=Bound(lib,name,'cycle',x,copies)
    cut=Bound(lib,name,'cut35',x,copies)
    g=x.detach().requires_grad_()
    def make_op(key):
        def call(v):
            if key=='view':return v.new_zeros(h.shape).scatter_add_(0,d[:,None].expand_as(v),v)
            if key=='row':return v.new_zeros(h.shape).index_add_(0,d,v)
            t0=d.argsort(stable=True) if key.startswith('now') else p
            if key=='chain':
                return SortedSum.apply(v.index_select(0,t0),ordered,m)
            return Direct.apply(v,d,t0,cut if key.endswith('35')else m,key=='rotate')
        def train():
            y=call(g)
            return y,t.autograd.grad(y,g,h)[0]
        return lambda:call(x),train
    keys=['row','view','chain','cache','now','cache35','now35','rotate']
    ops={k:make_op(k) for k in keys}
    for fw,back in ops.values():
        check(fw(),expected[0]);wait()
        check(back(),expected);wait()
    return ops,dict(inputs=[digest(u)for u in host],expected=[digest(u)for u in expected],perm=digest(p)),dict(
        sort=lambda:d.argsort(stable=True),reorder=lambda:x.index_select(0,p),
        two=lambda:x.index_select(0,d.argsort(stable=True)))
def main(folder,seed,build_path):
    dev,wait,meta=setup(True)
    root=Path(folder).resolve();root.mkdir()
    lib=library(build_path)
    z=dict(about=meta,seed=seed,cases={})
    captured={}
    for i,(name,copies)in enumerate([('skew',1),('skew',512),('skew',2048),('even',512),('hot',512)]):
        ops,r,cost=make_jobs(lib,name,copies,dev,wait)
        k=name+'_'+str(copies)
        z['cases'][k]=r
        r['prepare']=timing(cost,wait,seed+3*i,31)
        for j,kind in enumerate(['infer','train']):
            jobs={a:b[j] for a,b in ops.items()}
            tm=r[kind]=timing(jobs,wait,seed+3*i+1+j,31)
            if name=='skew' and copies==512:captured.update({kind+'_'+a:f for a,f in jobs.items()})
            print('IN',k,kind,tm['median'],flush=True)
    z['trace']=profile(captured,root/'raw',5,seed)
    save(root/'incoming.json',z)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),sys.argv[3])
