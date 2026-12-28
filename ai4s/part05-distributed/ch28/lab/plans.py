"""Immutable input, changing placement. Edge IDs and local positions are independent."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import hashlib,json

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def stats(v):
    z=np.asarray(v,dtype=np.float64)
    return dict(rows=list(map(int,v)),mean=z.mean().item(),maximum=int(z.max()),variance=z.var().item())
def ints(a):
    return np.ascontiguousarray(a,dtype=np.int64)
@dataclass(frozen=True)
class Graph:
    n:int
    src:np.ndarray
    dst:np.ndarray
    weight:np.ndarray
    def __post_init__(self):
        if self.n<2 or any(z.ndim!=1 for z in (self.src,self.dst,self.weight)):raise ValueError('rank')
        if len(self.dst)!=len(self.src) or len(self.src)!=len(self.weight):raise ValueError('edge count')
        for z in (self.src,self.dst):
            if z.dtype!=np.int64 or not ((z>=0)&(z<self.n)).all():raise ValueError('global IDs')
        if self.weight.dtype!=np.float32 or not np.isfinite(self.weight).all():raise ValueError('weights')
        for v in (self.src,self.dst,self.weight):v.flags.writeable=False
    def signature(self):
        return [self.n,digest(self.src),digest(self.dst),digest(self.weight)]
    def degree(self):
        return np.bincount(self.dst,minlength=self.n)
def tiny():
    a=[(5,0),(0,1),(1,2),(2,3),(3,4),(4,5),(5,4),(2,1),(2,4),(5,2)]
    s,d=zip(*a)
    return Graph(6,ints(s),ints(d),np.ones(10,np.float32))
def ring(n,kind='hot'):
    if n%4 or n<256 or kind not in ('hot','flat','matched'):raise ValueError('invalid ring')
    deg=np.full(n,22 if kind=='matched' else 8,dtype=np.int64)
    if kind=='hot':deg[:n//4]=64
    dst=np.repeat(np.arange(n,dtype=np.int64),deg)
    offsets=np.arange(len(dst))-(deg.cumsum()-deg)[dst]+1
    src=(dst-offsets)%n
    weights=(((dst*3+offsets*5)%11)-5).astype(np.float32)/8
    return Graph(n,src,dst,weights)
def owner_at(n,k):
    if not 0<k<n:raise ValueError('empty part')
    return ints(np.arange(n)>=k)
def choose(graph,rule):
    if rule=='node':return owner_at(graph.n,graph.n//2)
    if rule=='scatter':return np.arange(graph.n,dtype=np.int64)%2
    if rule not in ('edges','mixed'):raise KeyError(rule)
    # Split the prefix at the nearest half of the declared cost, breaking ties by lowest ID.
    prefix=(graph.degree()+(8 if rule=='mixed'else 0)).cumsum()
    return owner_at(graph.n,int(np.argmin(np.abs(2*prefix[:-1]-prefix[-1])))+1)

@dataclass(frozen=True)
class Table:
    own:np.ndarray            # local feature row -> global ID
    receive:np.ndarray        # borrowed slot -> global source ID
    transmit:np.ndarray       # packet row -> local feature row
    restore:np.ndarray        # borrowed edge -> received slot
    rows:np.ndarray           # local edge -> canonical edge ID
    source:np.ndarray         # local edge -> extended feature row
    target:np.ndarray         # local edge -> owned destination row
    def size(self):return sum(a.nbytes for a in self.__dict__.values())
    def store(self,verbose):
        return {k:v.tolist()if verbose else [len(v),digest(v)]for k,v in self.__dict__.items()}
def build(graph,owner,mode='once',order=None):
    if owner.shape!=(graph.n,)or owner.dtype!=np.int64 or set(np.unique(owner))!={0,1}:
        raise ValueError('need both owners')
    if mode not in ('once','edge'):raise ValueError('packet format')
    if order is None:order=np.arange(graph.n)
    else:
        if order.dtype!=np.int64 or order.shape!=(graph.n,)or not np.array_equal(np.sort(order),np.arange(graph.n)):
            raise ValueError('not a permutation')
    parts=[];ordinal=np.empty(graph.n,dtype=np.int64)
    for i in (0,1):
        nodes=order[owner[order]==i];ordinal[nodes]=np.arange(len(nodes));parts.append(nodes)
    needs=[];entries=[]
    for i in (0,1):
        rows=np.flatnonzero(owner[graph.dst]==i)
        source=graph.src[rows];foreign=owner[source]!=i
        remote=source[foreign]
        if mode=='once':
            listing,back=np.unique(remote,return_inverse=True)
        else:listing=remote;back=np.arange(len(remote))
        read=ordinal[source]
        read[foreign]=len(parts[i])+back
        needs.append(listing)
        entries.append((back,rows,read,ordinal[graph.dst[rows]]))
    return [Table(parts[i],needs[i],ordinal[needs[1-i]],*entries[i])for i in (0,1)]
def verify(g,tables):
    assert np.array_equal(np.sort(np.concatenate([a.own for a in tables])),np.arange(g.n))
    assert np.array_equal(np.sort(np.concatenate([a.rows for a in tables])),np.arange(len(g.dst)))
    for a,b in (tables,tables[::-1]):
        assert np.array_equal(a.own[a.transmit],b.receive)
        assert np.array_equal(a.own[a.target],g.dst[a.rows])
        assert np.array_equal(np.r_[a.own,a.receive][a.source],g.src[a.rows])
        assert not len(np.intersect1d(a.own,a.receive))
def signature(g,plans):
    return [g.signature(),[[digest(z) for z in v.__dict__.values()]for v in plans]]
def report(g,p,verbose=False):
    verify(g,p)
    return dict(nodes=stats([len(a.own)for a in p]),edges=stats([len(a.rows)for a in p]),
                cut=stats([len(a.restore)for a in p]),fetch=stats([len(a.receive)for a in p]),
                bytes=stats([a.size()for a in p]),tables=[a.store(verbose)for a in p])
def lesson():
    g=tiny();examples={}
    for name,owner in [('abc',ints([0,0,0,1,1,1])),('aef',ints([0,1,1,1,0,0]))]:
        examples[name]={k:report(g,build(g,owner,k),True)for k in ('edge','once')}
    limits={}
    for k in ('flat','hot','matched'):
        q=ring(8192,k)
        limits[k]=dict(out=np.bincount(np.bincount(q.src,minlength=q.n)).tolist(),
            inc=np.bincount(q.degree()).tolist(),cases={r:report(q,build(q,choose(q,r)))for r in ('node','edges','mixed','scatter')})
    failures=[]
    for bad in (np.zeros(6,dtype=np.int64),ints([1,2,2,1,2,2])):
        try:build(g,bad)
        except ValueError as e:failures.append(str(e))
        else:raise AssertionError
    try:build(g,choose(g,'node'),order=ints([0,1,3,3,4,5]))
    except ValueError as e:failures.append(str(e))
    else:raise AssertionError
    return dict(s=g.src.tolist(),d=g.dst.tolist(),tiny=examples,cases=limits,refused=failures)
if __name__=='__main__':
    import sys
    with Path(sys.argv[1]).open('x')as f:json.dump(lesson(),f,indent=1)
