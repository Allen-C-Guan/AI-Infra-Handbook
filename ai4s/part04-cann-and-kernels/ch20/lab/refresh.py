"""Compare the best intact-row schedule with native scatter for permuted edge arrival."""
from incoming import Direct
from device import *

def main(folder,seed,build_path):
    root=Path(folder).resolve();root.mkdir()
    dev,wait,meta=setup(True);lib=library(build_path)
    copies=2048
    host=make('skew',copies,shuffled=True)
    expected=reference(host)
    x,d,h=tuple(u.to(dev)for u in host)
    p=d.argsort(stable=True)
    check(d.index_select(0,p),make('skew',copies)[1])
    b=Bound(lib,'skew','cycle',x,copies)
    g=x.detach().requires_grad_()
    def operation(v,tag):
        if tag=='view':return t.zeros_like(h).scatter_add_(0,d[:,None].expand_as(v),v)
        plan=p if tag=='prior'else d.argsort(stable=True)
        return Direct.apply(v,d,plan,b,True)
    def backward(k):
        y=operation(g,k)
        return y,t.autograd.grad(y,g,h)[0]
    names=['view','prior','now']
    r=dict(about=meta,seed=seed,order=digest(p),expected=[digest(u)for u in expected])
    for k in names:
        a=operation(x,k);z=operation(-x,k);wait()
        assert a.data_ptr()!=z.data_ptr()
        check(a,expected[0]);check(z,-expected[0]);check(backward(k),expected)
    funcs={k:lambda k=k:operation(x,k)for k in names}
    gradient={k:lambda k=k:backward(k)for k in names}
    r['infer']=timing(funcs,wait,seed,41)
    r['train']=timing(gradient,wait,seed+1,41)
    r['trace']=profile(gradient,root/'prof',5,seed)
    print('RESULT',r['infer']['median'],r['train']['median'],flush=True)
    save(root/'refresh.json',r)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),sys.argv[3])
