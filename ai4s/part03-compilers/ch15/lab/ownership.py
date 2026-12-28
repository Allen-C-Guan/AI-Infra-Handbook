"""Model producer ownership and a transactional change of ordered topology or coordinates."""
from specimen import *
from dataclasses import dataclass

@dataclass(frozen=True)
class Token:
    owner:object
    topology:int
    points:int
    revision:int
def groups(n,j):
    # Grouping by destination is independent of coordinates or source ids.
    order=t.argsort(j,stable=True)
    end=t.bincount(j,minlength=n).cumsum(0)
    return order,end
def reduce_grouped(order,end,w):
    z=w.index_select(0,order)
    return t.segment_reduce(z,'sum',offsets=t.cat([end.new_zeros(1),end]))
def toy():
    return (t.tensor([[0.,0.],[1.,0.],[0.,1.],[3.,0.]]),
            t.tensor([0,1,2,3]),t.tensor([1,2,1,0]))
def versions():
    p,i,j=toy()
    q=t.tensor([3,2,0,1])
    m=p.clone();m[2,1]=2.
    return dict(base=(p,i,j),permuted=(p,i[q],j[q]),moved=(m,i,j),
                rewired=(p,i,t.tensor([1,2,0,1])),source=(p,t.tensor([3,1,2,3]),j),
                translated=(p+3,i,j))
class Owner:
    """Single writer and synchronous CPU use. Readers only see copies and opaque tickets."""
    def __init__(self,*data):
        self._owner=object();self._ver=None;self._plan=self._w=None
        self.commits=0;self.plans=0;self.features=0
        self.commit(*data)
    def commit(self,p,i,j):
        # Stage and validate owned copies before invalidating anything.
        p,i,j=(x.detach().clone()for x in (p,i,j))
        validate(p,i,j)
        first=self._ver is None
        regroup=first or len(p)!=len(self._p)or not j.equal(self._j)
        links=regroup or not i.equal(self._i)
        pos=first or not p.equal(self._p)
        if regroup:self._plan=None
        if links or pos:self._w=None
        self._p,self._i,self._j=p,i,j
        self.commits+=1
        self._ver=Token(self._owner,1 if first else self._ver.topology+int(links),
                         1 if first else self._ver.points+int(pos),self.commits)
        return self._ver
    def snapshot(self,key):
        if key!=self._ver:raise ValueError('wrong owner or stale request')
        return tuple(x.clone()for x in (self._p,self._i,self._j))
    def evaluate(self,key,train=False):
        if key!=self._ver:raise ValueError('wrong owner or stale request')
        if self._plan is None:
            self._plan=groups(len(self._p),self._j);self.plans+=1
        if train:
            p=self._p.clone().requires_grad_()
            w=geometry(p,self._i,self._j)
        else:
            if self._w is None:
                self._w=geometry(self._p,self._i,self._j);self.features+=1
            w=self._w
        out=reduce_grouped(*self._plan,w)
        if train:return out,p
        return out
def cache_examples():
    ans={}
    for tag,x in versions().items():
        a=Owner(*toy())
        token=a.commit(*toy())
        a.evaluate(token);a.evaluate(token)
        key=a.commit(*x)
        view=a.snapshot(key)
        view[0].fill_(99);view[1].fill_(3)
        values=a.evaluate(key)
        ref,up,dx=reference(x)
        assert values.equal(ref)
        out,p=a.evaluate(key,True)
        got,=t.autograd.grad(out,p,up)
        assert got.equal(dx)
        bad=0
        for stale in [token,Token(object(),key.topology,key.points,key.revision)]:
            try:a.evaluate(stale)
            except ValueError:bad+=1
        assert bad==2
        # Failed commit must leave the previous generation usable.
        try:a.commit(x[0],x[1]+len(p),x[2])
        except ValueError:pass
        else:raise AssertionError
        assert a.evaluate(key).equal(values)
        old=toy()
        w=geometry(*x)
        wrong1=reduce_grouped(*groups(4,old[2]),w)
        wrong2=reduce_grouped(*groups(4,x[2]),geometry(*old))
        ans[tag]=dict(order=groups(4,x[2])[0].tolist(),end=groups(4,x[2])[1].tolist(),weight=w.flatten().tolist(),
                      output=values.flatten().tolist(),wrong_plan=wrong1.flatten().tolist(),
                      wrong_weights=wrong2.flatten().tolist(),dx=got.tolist(),
                      plans=a.plans,features=a.features,tokens=[key.topology,key.points,key.revision],
                      stale=bad,cached_differentiable=values.requires_grad)
    return ans
def compare(xs):
    a,b=xs[:2]
    p,i,j=a;q,u,v=b
    one=set(zip(i.tolist(),j.tolist()));two=set(zip(u.tolist(),v.tolist()))
    expected,w,dx=reference(b)
    true=work(*b)
    compatible(true,expected)
    bad=work(q,i,j)
    wrong=bad!=true
    err=(bad-true).abs().flatten()
    k=err.argmax().item()
    owner=Owner(*a)
    ver=owner.commit(*b)
    out,leaf=owner.evaluate(ver,True)
    got=t.autograd.grad(out,leaf,w)[0]
    return dict(n=len(p),e=len(i),overlap=len(one&two),slots=((i==u)&(j==v)).sum().item(),
        dst_mismatch=(j!=v).sum().item(),mismatch=wrong.sum().item(),largest=k,
        above_tolerance=(~t.isclose(bad,true,rtol=3e-5,atol=1e-6)).sum().item(),
        max_abs=err.max().item(),correct=true[k].item(),stale=bad[k].item(),
        memberships=[t.nonzero(tgt==k).numel()for tgt in (j,v)],
        senders=[src[tgt==k].tolist()for src,tgt in ((i,j),(u,v))],
        plan_error=compatible(out,expected),gradient_error=compatible(got,dx))
def main(src,dest):
    t.set_num_threads(1)
    r=compare(inputs(src,2))
    print(r)
    dump(dest,dict(source=load(src/'source.json'),pair=r,toy=cache_examples()))
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2])
