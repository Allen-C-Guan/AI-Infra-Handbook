"""Demonstrate a change in the attribution of time. CPU only, no profiling in timed regions."""
from pathlib import Path
from dataclasses import dataclass
import torch,sys,platform,random,statistics,json,time

N,K,C,F=2048,8,4,8
E=N*K
@dataclass(frozen=True)
class Plan:
    # The producer guarantees a new token on *any* change of mesh, ordering, membership or edges.
    revision:tuple
    external:torch.Tensor
    features:torch.Tensor

def fixture(dynamic):
    table=torch.arange(N,dtype=torch.int64)*7+101
    base=(torch.arange(N*C).reshape(N,C)%23).float()
    seq=[]
    k=torch.arange(E)
    for f in range(F):
        rev=f if dynamic else 0
        rows=(k*619+rev*11)%N
        values=((k[:,None]*3+torch.arange(C)+f*2)%17-8).float()
        seq.append(Plan(('coast',0,rev),table[rows],values))
    return table,base,seq

def build(table,req):
    r=torch.searchsorted(table,req.external)
    # Reject unknown IDs before aggregation. The fixed fixture has distinct, sorted keys.
    if (r==len(table)).any().item() or not torch.equal(table[r],req.external):
        raise ValueError('unknown ID')
    return r
def prepare(table,seq,reuse):
    last=None;ids=None
    for p in seq:
        if not reuse or p.revision!=last:
            ids=build(table,p)
            last=p.revision
        yield ids,p.features

def solve(base,items):
    x=base
    for r,v in items:x=x.index_add(0,r,v)
    return x
def double_buffer(base,items):
    x=base
    buf=[torch.empty_like(base),torch.empty_like(base)]
    for j,(r,v) in enumerate(items):
        x=torch.index_add(x,0,r,v,out=buf[j%2])
    return x
def reference(table,base,seq):
    a=base.tolist();keys={v:k for k,v in enumerate(table.tolist())}
    for rec in seq:
        for ident,row in zip(rec.external.tolist(),rec.features.tolist()):
            j=keys[ident]
            for k,n in enumerate(row):a[j][k]+=n
    return torch.tensor(a)
def clock(fn):
    t=time.perf_counter_ns()
    value=fn()
    return (time.perf_counter_ns()-t)/1000,value
def trial(seed,dynamic):
    table,base,seq=fixture(dynamic)
    old=base.clone();truth=reference(table,base,seq)
    # A batch begins with an immutable table and eight external query arrays.
    # The two prepacked controls explicitly exclude translation.
    ready=list(prepare(table,seq,False))
    stale=solve(base,[(ready[0][0],m)for i,m in ready])
    mismatch=(truth!=stale).nonzero()
    assert bool(len(mismatch))==dynamic
    idx=mismatch[0].tolist()if dynamic else [0,0]
    jobs=dict(rebuild=lambda:solve(base,prepare(table,seq,False)),
              reuse=lambda:solve(base,prepare(table,seq,True)),
              core=lambda:solve(base,ready),
              buffered=lambda:double_buffer(base,ready),
              prepare=lambda:list(prepare(table,seq,False)))
    def one(name):
        us,y=clock(jobs[name])
        if name=='prepare':
            assert all(torch.equal(t[0],r)for t,(r,v)in zip(y,ready))
        else:assert torch.equal(y,truth)
        assert torch.equal(base,old)
        return us
    rnd=random.Random(seed)
    order=list(jobs)
    rnd.shuffle(order);initial=order.copy();first={k:one(k) for k in order}
    for _ in range(3):
        rnd.shuffle(order)
        for k in order:one(k)
    orders=[];samples={k:[]for k in jobs}
    for _ in range(21):
        rnd.shuffle(order);orders.append(order.copy())
        for k in order:samples[k].append(one(k))
    med={k:statistics.median(v)for k,v in samples.items()}
    delta=[x-y for x,y in zip(samples['rebuild'],samples['reuse'])]
    return dict(dynamic=dynamic,first_order=initial,first_us=first,order=orders,raw_us=samples,
                median_us=med,paired_us=statistics.median(delta),win=sum(x>0 for x in delta),
                checksum=float(truth.sum()),wrong_checksum=float(stale.sum()),mismatches=len(mismatch),
                witness=[idx,truth[tuple(idx)].item(),stale[tuple(idx)].item()])
def main(dest,seed):
    torch.set_num_threads(1)
    tables=fixture(False)
    q=tables[2][0];q.external[0]+=1
    try:build(tables[0],q)
    except ValueError:pass
    else:raise AssertionError
    with torch.no_grad():result=[trial(seed,False),trial(seed+1,True)]
    info=dict(torch=torch.__version__,threads=torch.get_num_threads(),arch=platform.machine(),
              n=N,k=K,c=C,frames=F,seed=seed,repetitions=21,warm=3,results=result)
    with dest.open('x')as f:json.dump(info,f,indent=1)
    for d in result:print(d['dynamic'],d['median_us'],d['paired_us'],d['win'],d['mismatches'],d['witness'])
if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
