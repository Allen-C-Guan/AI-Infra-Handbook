"""Small exact examples on CPU. No device calls."""
from engine import *
def layouts():
    plain=t.arange(8*37,dtype=t.float32).reshape(8,37)
    wide=t.full((8,76),-1.)
    wide[:,1:75:2]=plain
    return {'plain':plain,'transposed':plain.t().contiguous().t(),'slice':wide[:,1:75:2]}
def rows_of(x,r,unit=32):
    assert x.dtype==t.float32 and 0<=r<x.size(0)
    u,v=x.stride()
    pos=[(x.storage_offset()+r*u+c*v)*4 for c in range(x.size(1))]
    assert min(pos)>=0 and max(pos)+4<=x.untyped_storage().nbytes()
    blocks=sorted({p//unit for p in pos})
    return dict(row=r,bytes=pos,blocks=blocks)
def addresses():
    z={}
    for key,v in layouts().items():
        check(v,layouts()['plain'])
        z[key]=dict(shape=list(v.shape),stride=list(v.stride()),offset=v.storage_offset(),
                    rows=[rows_of(v,k)for k in range(len(v))])
    return z
def motifs():
    z={};x=layouts()['plain']
    for name,s,d in [('source',[2,2,2,0],[0,1,2,3]),('target',[0,1,2,3],[2,2,2,0]),('apart',[0,2,4,6],[1,3,5,7])]:
        def counts(ids):
            rows=[set(rows_of(x,j)['blocks'])for j in ids]
            return [sum(len(r)for r in rows),len(set().union(*rows))]
        z[name]=dict(s=s,d=d,read=counts(s),write=counts(d))
    return z
def failures():
    x=t.arange(12.).reshape(4,3);j=t.tensor([2,2,0])
    b=j[:,None];idx=b.expand(-1,3)
    src=t.tensor([[1.,3.,5.],[2.,4.,6.],[3.,7.,9.]])
    a=t.zeros_like(x)
    part=a.scatter_add(0,b,src)
    allcols=a.scatter_add(0,idx,src)
    assert t.equal(part[:,0],allcols[:,0])and not part[:,1:].any()
    assert t.equal(allcols,a.index_add(0,j,src))
    flip=idx.clone();flip[1,1]=1
    irregular=a.scatter_add(0,flip,src)
    assert not t.equal(irregular,allcols)
    operand=src.clone().requires_grad_()
    def bad_grad():
        y=a.scatter_add(0,b,operand)
        return t.autograd.grad(y,operand,t.ones_like(y))
    def reject(fn):
        try:fn()
        except (RuntimeError,IndexError)as e:return type(e).__name__+': '+str(e).splitlines()[0][:200]
        raise AssertionError('expected an exception')
    errors={k:reject(fn) for k,fn in dict(rank=lambda:x.gather(0,j),
       high=lambda:x.index_select(0,t.tensor([4])),negative=lambda:x.gather(0,t.tensor([[-1]])),
       dtype=lambda:x.gather(0,idx.float()),grad=bad_grad).items()}
    assert t.equal(x.scatter_add(0,idx[:0],src[:0]),x)
    return dict(one=part.tolist(),every=allcols.tolist(),irregular=irregular.tolist(),errors=errors,
                view=list(idx.stride()),index_bytes=idx.untyped_storage().nbytes())
class Topology:
    """Host-side topology owner. Replace a whole version, never expose it for edits."""
    def __init__(self,s,d,n):
        self.generation=0;self.n=n;self.replace(s,d)
    def replace(self,s,d):
        if s.shape!=d.shape or s.ndim!=1:raise ValueError('shape')
        for v in (s,d):
            if v.device.type!='cpu' or v.dtype!=t.long:raise ValueError('host int64')
            if len(v)and(int(v.min())<0 or int(v.max())>=self.n):raise ValueError('range')
        self._s=s.clone();self._d=d.clone();self.generation+=1;self._plans={}
    def lookup(self,key):
        if key not in self._plans:self._plans[key]=plan(self._s,self._d,key)
        return self._plans[key]   # read-only by contract
def invalidation():
    base=toy()
    owner=Topology(base.s,base.d,len(base.x))
    r=owner.lookup('src')
    q=base._replace(x=-base.x,w=base.w+1)
    assert r is owner.lookup('src')
    check(train(inputs(q),r,True),gold(q))
    stale=apply(base,r)[0]
    change=base._replace(s=base.s.clone(),d=base.d.clone())
    ptr=change.s.data_ptr()
    change.s[0]=0
    assert change.s.data_ptr()==ptr
    assert not t.equal(apply(change,r)[0],gold(change)[0])
    owner.replace(change.s,change.d)
    r2=owner.lookup('src')
    check(train(inputs(change),r2,True),gold(change))
    assert r is not r2
    again=change._replace(d=change.d.clone());again.d[1]=2
    owner.replace(again.s,again.d)
    check(train(inputs(again),owner.lookup('src'),True),gold(again))
    return dict(generation=owner.generation,old=stale.tolist(),new=gold(change)[0].tolist(),last=gold(again)[0].tolist())

def order_error():
    cases=[[2**24,1.,-2**24],[2**24,-2**24,1.]]
    out=[]
    for v in cases:
        z=t.tensor(0.,dtype=t.float32)
        for a in v:z=z+a
        out.append(z.item())
    assert out==[0.,1.]
    return out
def small():
    q=toy();r=plan(q.s,q.d,'src')
    ref=gold(q)
    for mode in ('raw','src','dst'):
        p=plan(q.s,q.d,mode)
        for op in ('row','view'):check(train(inputs(q),p,True,op),ref)
    check(explicit(q,r),ref)
    m=q.x[r.s]*q.w[r.p]
    wrong=m[r.p]
    assert not t.equal(wrong,ref[1])
    a=q.dy[q.d]+q.dm
    dx=a*q.w
    bad=t.zeros_like(q.x)
    for k,i in enumerate(q.s):bad[i]=dx[k]
    assert bad[2].tolist()==[44.,44.] and ref[2][2].tolist()==[39.,39.]
    return dict(inputs=[v.tolist()for v in q],p=r.p.tolist(),inv=r.inv.tolist(),
       outputs=[v.tolist()for v in ref],wrong=wrong.tolist(),coefficient=a.tolist(),
       dx=dx.tolist(),overwrite=bad.tolist(),sorted_dw=ref[3][r.p].tolist())
def record():
    return dict(address=addresses(),motifs=motifs(),small=small(),negative=failures(),
         cache=invalidation(),rounding=order_error())
if __name__=='__main__':
    setup(False)
    save(sys.argv[1],record())
