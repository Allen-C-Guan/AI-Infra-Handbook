"""A host contract for repeated, compact, already grouped receiver segments."""
from clocks import *
from contract import make,reference,boundaries,PATTERNS,E,F,N,manifest,digest,guard,accept
import itertools
from dataclasses import dataclass
TILE=8
PIPE=('serial','two','lookahead','barrier','tree','packed')
LIMIT=4096

def edges(ptr,total):
    if not isinstance(ptr,(list,tuple))or not ptr:raise ValueError('need host boundaries')
    if any(type(n)!=int for n in ptr):raise TypeError('host offsets are integers')
    if ptr[0]!=0 or ptr[-1]!=total:raise ValueError('endpoints')
    if any(x>y for x,y in zip(ptr,ptr[1:])):raise ValueError('reverse interval')
    return tuple(ptr)

def word(ptr):
    p=edges(ptr,E)
    if len(p)!=N+1:raise ValueError('nine boundaries required')
    return sum(x<<(8*i)for i,x in enumerate(p[1:]))
def decode(code):
    return (0,)+tuple(code>>(8*i)&255 for i in range(8))
def receiver(p,copies=1):
    return [r+i*(len(p)-1)for i in range(copies)for r,(a,b)in enumerate(zip(p,p[1:]))for _ in range(b-a)]
@dataclass(frozen=True)
class Plan:
    ptr:tuple
    mode:int=4
    cut:int=-1
    rotate:bool=False
    teams:int=16
    def __post_init__(self):
        object.__setattr__(self,'ptr',edges(self.ptr,E))
        word(self.ptr)
        if type(self.mode)!=int or not 0<=self.mode<len(PIPE):raise ValueError('mode')
        if type(self.teams)!=int or not 1<=self.teams<=16:raise ValueError('teams')
        if type(self.cut)!=int or not -1<=self.cut<N:raise ValueError('cut')
        if type(self.rotate)!=bool:raise TypeError('rotate')
        if self.cut>=0 and self.ptr[self.cut+1]-self.ptr[self.cut]<4:raise ValueError('short row')
        if self.mode==5 and (self.cut>=0 or self.rotate):raise ValueError('packed owns all rows')
    @property
    def config(self):return (list(self.ptr),self.mode,self.cut,self.rotate,self.teams)
    @property
    def per_copy(self):return 4*F*4 if self.cut>=0 else 0
    def split(self):
        from dataclasses import replace
        return replace(self,cut=max(range(N),key=lambda i:self.ptr[i+1]-self.ptr[i]))
    def assign(self,turn=0):
        # (row, begin, end, scratch row or -1)
        if self.mode==5:return [[(r,x,y,-1) for r,(x,y)in enumerate(zip(self.ptr,self.ptr[1:]))]]
        jobs=[]
        for lane in range(4):
            role=(lane+turn*int(self.rotate))%4
            group=[(r,self.ptr[r],self.ptr[r+1],-1) for r in (role,role+4) if r!=self.cut]
            if self.cut>=0:
                i=self.cut;x,y=self.ptr[i:i+2];n=y-x
                group.append((i,x+n*role//4,x+n*(role+1)//4,role))
            jobs.append(group)
        return jobs
def policy(p,copies,workspace,max_skew=1.5):
    # Proposal for the load model only. Hardware measurements may reject the split.
    row=Plan(p,4,-1,True)
    part=row.split()
    if workspace<copies*part.per_copy:return row
    a,b=(max(costs(v,copies))for v in (row,part))
    return part if a>max_skew*b else row
def costs(p,copies):
    teams=min(copies,p.teams)
    return [sum(sum(j[2]-j[1]for j in p.assign(t)[lane])for t,_ in enumerate(range(team,copies,teams)))
            for team in range(teams)for lane in range(len(p.assign()))]
def ownership(p,turn=0):
    rows=[[]for _ in range(N)];slots=[]
    for tasks in p.assign(turn):
        for r,a,b,s in tasks:
            assert 0<=a<=b<=E
            if s>=0:slots.append(s)
            rows[r].append((a,b,s))
    for i,v in enumerate(rows):
        v.sort()
        assert v[0][0]==p.ptr[i] and v[-1][1]==p.ptr[i+1]
        assert all(a[1]==b[0]for a,b in zip(v,v[1:]))
        assert [u[2]for u in v]==(list(range(4))if i==p.cut else[-1])
    assert sorted(slots)==(list(range(4))if p.cut>=0 else[])
def replay(x,p):
    z=x.new_empty(N,F);s=x.new_empty(4,F)
    for jobs in p.assign():
        for r,a,b,j in jobs:
            if j<0:z[r]=x[a:b].sum(0)
            else:s[j]=x[a:b].sum(0)
    if p.cut>=0:z[p.cut]=s.sum(0)
    return z,s if p.cut>=0 else None
def spans(p):
    # Exhaustive address proof for one sample. All indices below count elements.
    reads=[];outputs=[];work=[];moves=[]
    for lane,items in enumerate(p.assign()):
        for r,a,b,k in items:
            if p.mode!=5:
                step=140 if p.mode==4 else TILE
                for start in range(a,b,step):
                    count=min(b-start,step)
                    moves.append([lane,r,start*F,count,40*count])
            for i in range(a,b):reads.append([F*i,F*i+F])
            if k<0:outputs.append([F*r,F*r+F])
            else:work.append([F*k,F*k+F])
    if p.mode==5:moves=[[0,-1,0,140,5600]]
    if p.cut>=0:outputs.append([p.cut*F,(p.cut+1)*F])
    for ranges,n in [(reads,E),(outputs,N),(work,4 if p.cut>=0 else 0)]:
        assert sorted(ranges)==[[F*i,F*i+F]for i in range(n)]
    return dict(input=max(reads),output=max(outputs),scratch=max(work)if work else None,moves=moves,
                cells=[len(reads)*F,len(outputs)*F,len(work)*F])
def collision():
    # No device write. Track intended addresses even for the deliberately wrong pitches.
    return dict(input_last=[139*37,140*37-1],overread=[140*37,140*37+1,140*37+2],
        first_bad_pitch=40,expected=37,overwrite=list(range(37,40)),
        output_last=[7*37,8*37-1],guard=list(range(8*37,8*37+3)))
def plan_checks():
    plans={}
    for name in PATTERNS:
        ptr=boundaries(name)
        x,d,h=make(name);y,dx=reference((x,d,h))
        assert list(d.numpy())==receiver(ptr)and decode(word(ptr))==ptr
        record=plans[name]=dict(hex=f'{word(ptr):016x}',cases={})
        for j in range(6):
            base=Plan(ptr,j)
            for tag,choice in ([('whole',base),('split',base.split())]if j!=5 else [('whole',base)]):
                for turn in range(4):ownership(choice,turn)
                result,tmp=replay(x,choice)
                assert t.equal(result,y)
                record['cases'][PIPE[j]+'_'+tag]=dict(plan=choice.config,tasks=choice.assign(),access=spans(choice),
                   output=digest(result),partial=digest(tmp)if tmp is not None else None)
        rot=Plan(ptr,4,-1,True)
        for turn in range(4):ownership(rot,turn);ownership(rot.split(),turn)
        record['sweep']={str(c):dict(choice=policy(ptr,c,1<<30).cut,limited=policy(ptr,c,0).cut,
            peak=[max(costs(p,c))for p in (Plan(ptr),rot,rot.split())])for c in (1,2,16,17,32,64,128,512)}
    return dict(fixtures=manifest(),plans=plans,addresses=collision())
if __name__=='__main__':serial(lambda *args:plan_checks())
