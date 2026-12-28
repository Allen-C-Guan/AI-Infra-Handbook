"""One face at a time, or two faces deep plus a single diagonal value per tile."""
from pathlib import Path
import sys,json
import numpy as np
B=4
N=2*B

def part(p):
    i,j=p
    return 2*(i//B)+j//B

def neighbors(p):
    i,j=p
    return [(max(0,i-1),j),(min(N-1,i+1),j),(i,max(0,j-1)),(i,min(N-1,j+1))]

def need(points):
    return points.union(*(neighbors(p)for p in points))

def lookup(z,p):
    return (4*z[p]+sum(z[k]for k in neighbors(p)))/8

def oracle(a):
    out=a.copy()
    d=np.diff(a,axis=0)/8
    out[1:]-=d
    out[:-1]+=d
    d=np.diff(a,axis=1)/8
    out[:,1:]-=d
    out[:,:-1]+=d
    return out

def plan(depth):
    own=[{(i,j)for i in range(N)for j in range(N)if part((i,j))==r}for r in range(4)]
    wants=[]
    for pts in own:
        region=pts
        for _ in range(depth):region=need(region)
        wants.append(region-pts)
    return own,[[sorted(here & there) for there in wants] for here in own]

def exchange(c,z,depth,tag,diagonal=True):
    from mpi4py import MPI
    r=c.rank
    own,m=plan(depth)
    reads={};sends=[]
    out=z.copy()
    missed=[]
    for p in range(4):
        if not m[p][r]:continue
        if p==3-r and not diagonal:
            missed.extend(m[p][r])
            continue
        reads[p]=np.empty(len(m[p][r]))
    requests=[c.Irecv(v,p,tag)for p,v in reads.items()]
    for p in range(4):
        if not m[r][p] or (p==3-r and not diagonal):continue
        sends.append(np.array([z[k]for k in m[r][p]]))
        requests.append(c.Isend(sends[-1],p,tag))
    MPI.Request.Waitall(requests)
    for p,v in reads.items():out.update(zip(m[p][r],v,strict=True))
    for k in missed:out[k]=0. # deterministic placeholder, no uninitialized reads
    return out,dict(missing=missed,sent=sum(len(x)for x in sends),got=sum(len(x)for x in reads.values()))

def pair(c,z,method):
    r=c.rank
    own=set(z)
    if method=='one':
        ext,b=exchange(c,z,1,7)
        first={p:lookup(ext,p)for p in own}
        ready,d=exchange(c,first,1,8)
        log=[b,d]
    else:
        ext,b=exchange(c,z,2,9,method=='diamond')
        ready={p:lookup(ext,p)for p in need(own)}
        first={p:ready[p]for p in own}
        log=[b]
    return first,{p:lookup(ready,p)for p in own},log

def join(rows):
    y=np.zeros((N,N))
    for r,row in enumerate(rows):
        assert set(row)==plan(1)[0][r]
        for k,v in row.items():y[k]=v
    return y

def report(c):
    own,m=plan(2)
    out={}
    for sample in ('pulse','pattern'):
        initial=np.zeros((N,N))
        if sample=='pulse':initial[4,4]=64
        else:initial[:]=(np.arange(N*N).reshape(N,N)*13+5)%31
        z={p:initial[p]for p in own[c.rank]}
        ref=oracle(initial)
        data={}
        for mode in ('one','diamond','no_corner'):
            first,last,log=pair(c,z,mode)
            a=join(c.allgather(first))
            b=join(c.allgather(last))
            assert np.array_equal(a,ref)
            diff=b-oracle(ref)
            assert (not diff.any())==(mode!='no_corner')
            data[mode]=dict(rows=b.tolist(),delta=diff.tolist(),traffic=c.allgather(log))
        out[sample]=dict(initial=initial.tolist(),first=ref.tolist(),second=oracle(ref).tolist(),cases=data)
    return dict(size=c.size,send=m,examples=out)

if __name__=='__main__':
    from mpi4py import MPI
    c=MPI.COMM_WORLD
    assert c.size==4
    data=report(c)
    if not c.rank:
        with Path(sys.argv[1]).open('x')as f:json.dump(data,f,allow_nan=False,indent=1)
