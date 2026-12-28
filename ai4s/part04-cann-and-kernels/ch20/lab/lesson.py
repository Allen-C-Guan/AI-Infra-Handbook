"""Pre-device checks. Do not execute an invalid pointer or malformed boundary on an accelerator."""
from tasks import *
from clocking import setup,save,sys
from copy import deepcopy
from itertools import permutations

def ordered(values):
    acc=np.float32(0)
    for v in values:acc=np.float32(acc+np.float32(v))
    return float(acc)
def requests(name):
    ids=make(name)[1].tolist()
    groups=[ids[k:k+32]for k in range(0,E,32)]
    def replay(ids):
        v=make(name)[0].numpy()
        y=np.zeros((8,37),dtype=np.float32)
        seen=[];addresses=[]
        for off in range(0,E,32):
            keys=ids[off:off+32]
            for c in range(F):
                used=set()
                for key in set(keys):
                    lanes=[i for i,k in enumerate(keys)if k==key]
                    value=ordered(v[off+i,c]for i in lanes)
                    y[key,c]+=value
                    used.update(lanes)
                    if c==0:seen.append([off,key,sum(1<<i for i in lanes),lanes[0]])
                assert sorted(used)==list(range(len(keys)))
                addresses.extend([4*((off+i)*F+c) for i in used])
        assert sorted(addresses)==list(range(0,E*F*4,4))
        assert np.array_equal(y,reference(make(name))[0].numpy())
        return seen
    def counts(seq):
        return [len(set(seq[k:k+32]))for k in range(0,E,32)]
    u=make(name,shuffled=True)[1].tolist()
    return dict(size=list(map(len,groups)),distinct=counts(ids),shuffled=counts(u),
        plain=E*F,grouped=sum(counts(ids))*F,random=sum(counts(u))*F,keys=replay(ids))

def limits():
    ptr=list(boundaries('skew'));q=make('skew')[0]
    def wrong(i,v):
        out=ptr.copy();out[i]=v
        return out
    checks={}
    for k,p in [('negative',wrong(1,-1)),('backwards',wrong(4,100)),('end',wrong(-1,141)),
                ('start',wrong(0,1)),('short',ptr[:-1]),('float',wrong(6,137.0))]:
        try:validate(p)
        except ValueError as e:checks[k]=str(e)
        else:raise AssertionError(k)
    for k,v in [('transposed',q.T.contiguous().T),('dtype',q.double()),('rows',q[:-1])]:
        try:call_check(v,ptr)
        except ValueError as e:checks[k]=str(e)
        else:raise AssertionError(k)
    rec=build('skew','cut32')
    for tag,broken in [('gap',dict(lo=41)),('overlap',dict(lo=39)),('repeat',dict(slot=2))]:
        teams=deepcopy(rec['teams'])
        for b,ls in enumerate(teams):
            for i,job in enumerate(ls):
                if job.slot==1:ls[i]=job._replace(**broken)
        try:audit(ptr,teams)
        except ValueError as e:checks[tag]=str(e)
        else:raise AssertionError(tag)
    # Model a 40-element final write entirely in allocated host storage.
    full,x=guard(N*F)
    full[32+(N-1)*F:32+(N-1)*F+40]=0
    assert int((full[-32:]!=-4093).sum())==3
    checks['corrupted_guard']=3
    return checks

def run():
    z=dict(inputs=manifest(),negative=limits(),plans={},warp={},numeric={},addresses={})
    for name in PATTERNS:
        q=make(name);x,d,dy=q;y,g=reference(q)
        # Independently check the receiver-by-edge incidence matrix.
        a=t.zeros(N,E,dtype=t.float64)
        a[d,t.arange(E)]=1
        assert t.equal((a@x.double()).float(),y)
        assert t.equal((a.T@dy.double()).float(),g)
        records=z['plans'][name]={}
        for k in ('cycle','whole','cut32','cut35'):
            p=build(name,k);u,part=replay(x,p)
            assert t.equal(y,u)
            xg=x.detach().requires_grad_()
            v=decompose(xg,p)
            assert t.equal(y,v)and t.equal(t.autograd.grad(v,xg,dy)[0],g)
            seen=np.zeros(E,dtype=int)
            for b,team in enumerate(p['teams']):
                for j in team:
                    seen[j.lo:j.hi]+=1
                    val=j.word()
                    assert (val&255,(val>>8)&255,(val>>16)&15,val>>20)==(j.lo,j.length,j.row,j.slot)
            assert (seen==1).all()
            records[k]=dict(**p,partial=part[:,0].tolist(),expected=digest(u))
        z['warp'][name]=requests(name)
        z['addresses'][name]=[[j.lo,j.hi,j.lo*148,j.hi*148-1] for j in sorted(sum(build(name,'cut32')['teams'],[])) if j.length]
    z['numeric']={'orders':[dict(order=k,sum=ordered(k))for k in permutations([16777216.,1.,-16777216.])]}
    return z
if __name__=='__main__':setup(False);save(sys.argv[1],run())
