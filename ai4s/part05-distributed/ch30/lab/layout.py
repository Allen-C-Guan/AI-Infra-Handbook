"""A schedule in logical elements. No FFT, MPI or accelerator installation needed."""
from dataclasses import dataclass
from itertools import accumulate,product
from math import prod
import json
from pathlib import Path
def dump(p,obj):
    with Path(p).open('x')as f:json.dump(obj,f,indent=1,allow_nan=False)
def read(p):return json.loads(Path(p).read_text())
def sizes(n,p=2):
    if n<p:raise ValueError('these plans require a nonempty piece on each member')
    return tuple(n//p+(i<n%p)for i in range(p))
def starts(seq):return tuple(accumulate((0,)+tuple(seq[:-1])))
def part(n,i,p=2):
    l=sizes(n,p);s=starts(l)[i]
    return slice(s,s+l[i])
def side(n,j):
    assert 0<=j<n
    return int(j>=sizes(n)[0])
def owner(r):
    a,b=divmod(r,2)
    return ((2*a,2*a+1),(b,2+b))
def bind(x,k,v):
    ls=list(x);ls[k]=v
    return tuple(ls)
def offset(ix,dims):
    t=0
    for i,n in zip(ix,dims,strict=True):
        assert 0<=i<n
        t=t*n+i
    return t

@dataclass(frozen=True)
class Hop:
    group:tuple
    split:int
    join:int
    # sizes in global coordinates of this communication group
    grid:tuple
    def reverse(self):return Hop(self.group,self.join,self.split,self.grid)
    def plan(self,r,pad=False):
        pos=self.group.index(r);p=len(self.group)
        cuts=sizes(self.grid[self.split],p)
        parts=sizes(self.grid[self.join],p)
        source=bind(self.grid,self.join,parts[pos])
        dest=bind(self.grid,self.split,cuts[pos])
        blocks=[bind(source,self.split,v)for v in cuts]
        pieces=[bind(dest,self.join,v)for v in parts]
        out=list(map(prod,blocks))
        inc=list(map(prod,pieces))
        slot=max(cuts)*max(parts)*prod(self.grid[i]for i in range(3)if i not in (self.split,self.join))
        send=[slot]*p if pad else out
        recv=[slot]*p if pad else inc
        assert sum(out)==prod(source) and sum(inc)==prod(dest)
        return dict(group=self.group,member=pos,split=self.split,join=self.join,
            cuts=cuts,parts=parts,source=source,dest=dest,blocks=blocks,pieces=pieces,
            valid=out,taken=inc,send=send,recv=recv,so=starts(send),ro=starts(recv),
            remote=sum(send)-send[pos],useful=sum(out)-out[pos])
    def transport(self,global_in_group,pad=False):
        u,v=self.split,self.join
        s=global_in_group[v];t=global_in_group[u]
        p=len(self.group)
        m,n=sizes(self.grid[v],p),sizes(self.grid[u],p)
        i=next(j for j in range(p)if s<sum(m[:j+1]))
        j=next(j for j in range(p)if t<sum(n[:j+1]))
        r,q=self.group[i],self.group[j]
        a,b=self.plan(r,pad),self.plan(q,pad)
        src=bind(global_in_group,v,s-sum(m[:i]))
        dst=bind(global_in_group,u,t-sum(n[:j]))
        small=bind(src,u,dst[u])
        k=offset(small,a['blocks'][j])
        assert k==offset(small,b['pieces'][i])
        return dict(src=r,dst=q,before=offset(src,a['source']),within=k,
                    send=a['so'][j]+k,recv=b['ro'][i]+k,after=offset(dst,b['dest']))

def pencils(shape,r,cut=None):
    x,y,z=shape;k=z//2+1 if cut is None else cut
    a,b=divmod(r,2);row,col=owner(r)
    return Hop(row,2,1,(sizes(x)[a],y,k)),Hop(col,1,0,(x,y,sizes(k)[b]))

def four(shape,r,cut=None):
    p,q=pencils(shape,r,cut)
    return [p,q,q.reverse(),p.reverse()]

def map_at(shape,stage,xyz,pad=False):
    x,y,z=shape
    a=side(x,xyz[0]);b=side(z//2+1,xyz[2]);r=2*a+b
    p,q=pencils(shape,r)
    if stage==0:return p.transport(bind(xyz,0,xyz[0]-part(x,a).start),pad)
    if stage==1:return q.transport(bind(xyz,2,xyz[2]-part(z//2+1,b).start),pad)
    raise ValueError(stage)

def ledger(shape,pad=False,cut=None):
    ranks=[[h.plan(i,pad)for h in four(shape,i,cut)]for i in range(4)]
    for i,row in enumerate(ranks):
        for j,a in enumerate(row):
            for member,peer in enumerate(a['group']):
                inv=ranks[peer][j];pos=a['member']
                assert inv['recv'][pos]==a['send'][member]
                assert inv['taken'][pos]==a['valid'][member]
                assert inv['pieces'][pos]==a['blocks'][member]
    return ranks

def lesson():
    import numpy as np
    results=[]
    for shape in [(4,6,7),(4,6,8),(4,6,9),(5,7,12)]:
        x,y,z=shape;k=z//2+1
        axes=(x,y,k)
        grid=np.arange(prod(axes)).reshape(axes)
        sample=grid[:2,3:6].copy()
        view=sample.swapaxes(0,1);real=view.copy()
        def info(t):return dict(shape=t.shape,stride=[i//t.itemsize for i in t.strides],shares=np.shares_memory(t,sample))
        assert view[1,1,2]==sample[1,1,2] and real[1,1,2]==sample[1,1,2]
        for padded in (False,True):
            schedule=ledger(shape,padded)
            walks=[]
            for stage in (0,1):
                marks=[map_at(shape,stage,p,padded)for p in product(*map(range,axes))]
                for field,who in [('before','src'),('send','src'),('recv','dst'),('after','dst')]:
                    assert len(set((m[who],m[field]) for m in marks))==grid.size
                walks.append([map_at(shape,stage,p,padded)for p in [(0,4,2),(1,4,2),(3,5,3)]])
            results.append(dict(shape=shape,pad=padded,layouts=list(map(info,(sample,view,real))),
                ledger=schedule,walks=walks))
    return results
if __name__=='__main__':
    import sys
    dump(sys.argv[1],lesson())
