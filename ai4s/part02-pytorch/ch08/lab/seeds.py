"""Projection, diagonal, and a deliberately coupled counterexample, CPU FP64."""
import torch as t,sys,json
from pathlib import Path
from torch.func import jvp,vjp,vmap,jacrev,grad

def points(p):return p[:,0].square()+3*p[:,1]
def coupled(p):return points(p)+p[:,0].mean()
def attention(p):
    x=p[:,0]
    return (x[:,None]*x[None,:]/16).softmax(1)@p[:,1]
def by_seeds(f,p,width,hook=None):
    # Keep all points. At most width standard basis vectors and VJP rows live per loop
    # when retaining values only. Higher derivatives can keep earlier graphs alive.
    _,pull=vjp(f,p)
    result=[]
    for lo in range(0,len(p),width):
        ids=t.arange(lo,min(len(p),lo+width),device=p.device)
        row=t.arange(len(ids),device=p.device)
        seeds=p.new_zeros((len(ids),len(p)));seeds[row,ids]=1
        tile,=vmap(pull)(seeds)
        if hook is not None:hook.append(list(tile.shape))
        result.append(tile[row,ids])
        del tile
    return t.cat(result)

def evaluate(f,p):
    J=jacrev(f)(p)
    v=t.tensor([[1.,0.],[0.,1.],[-1.,0.],[2.,-1.]])
    w=t.tensor([1.,-2.,3.,0.])
    y,Jv=jvp(f,(p,),(v,))
    z,pull=vjp(f,p)
    wt,=pull(w);bank=[]
    assert t.allclose(y,z)
    t.testing.assert_close(Jv,t.einsum('ijk,jk->i',J,v))
    t.testing.assert_close(wt,t.einsum('ijk,i->jk',J,w))
    t.testing.assert_close(w@Jv,(wt*v).sum())
    single=vmap(jacrev(lambda u:f(u[None])[0]))(p)
    ids=t.arange(len(p))
    diag=J[ids,ids]
    tiled=by_seeds(f,p,3,bank)
    t.testing.assert_close(tiled,diag)
    t.testing.assert_close(jacrev(f,chunk_size=2)(p),J)
    all_rows=pull(t.ones_like(y))[0]
    if f is points:
        t.testing.assert_close(single,diag);t.testing.assert_close(all_rows,diag)
    else:
        assert not t.allclose(diag,single) and not t.allclose(diag,all_rows)
    return {k:v.tolist()for k,v in dict(x=p,y=y,full=J,v=v,w=w,Jv=Jv,pull=wt,
        single=single,summed=all_rows,diag=diag,tiled=tiled).items()}|dict(parts=bank,dot=(w@Jv).item())

def curvature():
    def energy(q):return 2*q[0]**2+q[0]*q[1]
    q=t.tensor([1.,2.])
    H=jacrev(grad(energy))(q)
    vectors=t.tensor([[1.,0.],[0.,1.],[1.,1.],[1.,-1.]])
    hv=vmap(lambda v:jvp(grad(energy),(q,),(v,))[1])(vectors)
    assert t.equal(hv,vectors@H.T)
    directional=(hv*vectors).sum(1)
    assert H.trace()==4 and directional[1]==0 and directional[2:].mean()==4
    def cubic(x):return x**4
    x=t.tensor(2.)
    exact=grad(grad(cubic))(x)
    diff=[]
    for h in (1.,.5,.125):
        val=(cubic(x+h)-2*cubic(x)+cubic(x-h))/(h*h)
        assert val==exact+2*h*h
        diff.append([h,float(val)])
    return dict(H=H.tolist(),v=vectors.tolist(),Hv=hv.tolist(),direction=directional.tolist(),
                trace=H.trace().item(),exact=float(exact),central=diff)
def main(out):
    t.set_default_dtype(t.float64);t.set_num_threads(1)
    p=t.tensor([[1.,0.],[2.,1.],[4.,-1.],[8.,2.]])
    info={fn.__name__:evaluate(fn,p)for fn in (points,coupled,attention)}
    info['curvature']=curvature()
    with out.open('x')as f:json.dump(info,f,indent=1)
    print(info['coupled']['diag'],info['attention']['diag'],info['curvature'])
if __name__=='__main__':main(Path(sys.argv[1]))
