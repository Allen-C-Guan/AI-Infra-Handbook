"""A CPU-only control. The host owns valid, immutable IDs; a revision owns the inverse.
The projection weights and features may be new in every request.
"""
from query import *
class Request:
    def __init__(self,x,y,i,j):
        n,q=x.shape[0],y.shape[0]
        validate(n,q,i,j)
        self.shape=n,q
        # Two immutable byte strings make the ordered list a snapshot.
        self.raw=(i.numpy().tobytes(),j.numpy().tobytes())
    def indices(self):
        return tuple(t.from_numpy(np.frombuffer(d,dtype=np.int64).copy())for d in self.raw)
class Plan:
    def __init__(self,request):
        self.owner=request
        n,q=request.shape
        i,j=[np.frombuffer(d,dtype=np.int64)for d in request.raw]
        keys,restore=np.unique(i*q+j,return_inverse=True)
        self.i=t.from_numpy(keys//q)
        self.j=t.from_numpy(keys%q)
        self.inverse=t.from_numpy(restore)
    def apply(self,request,features):
        if self.owner is not request or request.shape!=(len(features[0]),len(features[1])):
            raise ValueError('request or table changed')
        values=pairs(*features,self.i,self.j)
        return values.index_select(0,self.inverse)
def build(data):
    return Request(data[0],data[1],*data[-2:])
def row_identity():
    # Both rows have equal values but different owners. Coalescing by content gives the wrong gradient.
    u=t.tensor([[2.],[2.]],requires_grad=True)
    grad=t.tensor([1.,3.])
    out=u[:,0]
    bad=u[0,0].expand(2)
    return dict(output=out.tolist(),wrong=bad.tolist(),good_grad=t.autograd.grad(out,u,grad)[0].tolist(),
       bad_grad=t.autograd.grad(bad,u,grad)[0].tolist())
def measure(n,q,m,mode,seed):
    info,v,g,gold=shape_case(n,q,m,mode)
    r=build(v);p=Plan(r)
    work=ready(v,True)
    def packed(*a):return p.apply(r,a[:5])
    err=compare(evaluate(packed,work,g),gold)
    # New data, same ordering. Reuse the plan but never old values.
    other=(*[z*.5 for z in v[:4]],*v[4:])
    other_err=compare((p.apply(r,other[:5]),),reference(other,g)[:1])
    ri,rj=r.indices();ri=ri.flip(0);rj=rj.flip(0)
    new=Request(*v[:2],ri,rj)
    try:p.apply(new,v[:5])
    except ValueError as e:reject=str(e)
    else:raise AssertionError
    wrong=float((p.apply(r,v[:5])-pairs(*v[:5],ri,rj)).abs().max())
    assert wrong>0
    # All candidates start with resident CPU inputs. Charge unique and expansion
    # every time for rebuild; once per new request object for a reusable plan.
    jobs={'pairs':lambda:(pairs(*v),),'rows':lambda:(rows(*v),),'grid':lambda:(grid(*v),),
        'rebuild':lambda:(Plan(r).apply(r,v[:5]),),'reuse':lambda:(p.apply(r,v[:5]),)}
    timing=time_jobs(jobs,lambda:None,lambda k,z:compare(z,gold[:1]),seed)
    # Actual repeated sequences, never multiply a median to stand in for a measurement.
    runs=[]
    rng=random.Random(seed)
    for length in (1,4,16):
        tags=['grid','reuse']
        def sequence(tag):
            begin=time.perf_counter_ns()
            plan=Plan(r) if tag=='reuse'else None
            for step in range(length):
                values=v if step%2==0 else other
                y=grid(*values)if not plan else plan.apply(r,values[:5])
            dt=(time.perf_counter_ns()-begin)/1e3
            compare([y],[grid(*values).double()])
            return dt
        for rep in range(21):
            rng.shuffle(tags)
            runs.append(dict(length=length,us={k:sequence(k)for k in tags}))
    return dict(input=info,errors=err,changed_data=other_err,rejected=reject,stale_error=wrong,unique=p.i.numel(),
         extra_bytes=8*(p.i.numel()*2+p.inverse.numel()),timing=timing,windows=runs)
if __name__=='__main__':
    bind()
    z=dict(identity=row_identity())
    for k in ('mixed','repeat'):
        r=z[k]=measure(32,2048,32768,k,int(sys.argv[2]))
        print(k,r['unique'],r['timing']['median'],flush=True)
    save(sys.argv[1],z)
