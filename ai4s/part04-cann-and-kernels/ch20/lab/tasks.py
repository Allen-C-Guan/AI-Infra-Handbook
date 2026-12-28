"""Four processors. The scheduler models only the first pass and ignores fixed charges."""
from contract import *
from typing import NamedTuple

class Task(NamedTuple):
    row:int
    lo:int
    hi:int
    slot:int     # 0 = exclusive result, otherwise 1-based scratch index
    @property
    def length(self):return self.hi-self.lo
    def word(self):return self.lo+(self.length<<8)+(self.row<<16)+(self.slot<<20)

def split(ptr,cap):
    ptr=validate(ptr)
    if type(cap)!=int or cap<1 or cap>E:raise ValueError('cap')
    pieces=[]
    for r,(a,b)in enumerate(zip(ptr,ptr[1:])):
        if b-a<=cap:pieces.append(Task(r,a,b,0))
        else:
            for lo in range(a,b,cap):
                pieces.append(Task(r,lo,min(b,lo+cap),1+sum(v.slot>0 for v in pieces)))
    return pieces

def minimax(jobs):
    """Exact for the small fixtures. Equal-load processors are interchangeable in this model."""
    if len(jobs)>20:raise ValueError('enumeration only for small examples')
    order=sorted(range(len(jobs)),key=lambda j:-jobs[j].length)
    best=E+1;winner=None
    def place(k,loads,own):
        nonlocal best,winner
        if max(loads)>=best:return
        if k==len(jobs):
            best=max(loads);winner=own.copy();return
        j=order[k];u=jobs[j];seen=set()
        for b in sorted(range(4),key=lambda h:(loads[h],list(own.values()).count(h),h)):
            if loads[b]in seen:continue
            seen.add(loads[b]);own[j]=b;loads[b]+=u.length
            place(k+1,loads,own)
            loads[b]-=u.length;del own[j]
    place(0,[0]*4,{})
    return [winner[i]for i in range(len(jobs))]

def audit(ptr,teams):
    validate(ptr)
    if len(teams)!=4:raise ValueError('workers')
    items=sum(teams,[]);active=[];slots=[]
    for r in range(N):
        seg=sorted((q for q in items if q.row==r),key=lambda v:v.lo)
        if not seg or seg[0].lo!=ptr[r] or seg[-1].hi!=ptr[r+1]:raise ValueError('missing endpoint')
        if any(x.hi!=y.lo for x,y in zip(seg,seg[1:])):raise ValueError('not a partition')
        if any(u.length<0 or (len(seg)>1 and u.length==0) for u in seg):raise ValueError('invalid interval')
        if len(seg)==1:
            if seg[0].slot!=0:raise ValueError('exclusive target')
        else:
            active.append(r);slots.extend(q.slot for q in seg)
    if any(q.row<0 or q.row>=N for q in items):raise ValueError('row number')
    if slots!=list(range(1,len(slots)+1)):raise ValueError('partial slots')
    return active,len(slots)
def build(name,method):
    ptr=boundaries(name)
    cap={'cycle':140,'whole':140,'cut32':32,'cut35':35}[method]
    jobs=split(ptr,cap)
    assignment=[j.row%4 for j in jobs]if method=='cycle'else minimax(jobs)
    teams=[[q for q,b in zip(jobs,assignment)if b==k]for k in range(4)]
    active,slots=audit(ptr,teams)
    if len(active)>1 or slots>5:raise ValueError('device template covers one split row, at most 5 parts')
    loads=[sum(x.length for x in tasks)for tasks in teams]
    offsets=[0,*itertools.accumulate(map(len,teams))]
    words=offsets+[j.word()for j in sum(teams,[])]
    return dict(method=method,ptr=ptr,cap=cap,teams=teams,loads=loads,slots=slots,
            merge=active[0] if active else -1,extra=2*slots*F*4,words=words)
def replay(x,rec):
    call_check(x,rec['ptr'])
    audit(rec['ptr'],rec['teams'])
    partial=x.new_full((rec['slots'],F),float('nan'))
    y=x.new_full((N,F),float('nan'))
    for q in sum(rec['teams'],[]):
        v=x[q.lo:q.hi].sum(0)
        if q.slot:partial[q.slot-1]=v
        else:y[q.row]=v
    if rec['slots']:y[rec['merge']]=partial.sum(0)
    return y,partial
def decompose(x,rec):
    # Differentiable two-pass reference. Only rows with more than one piece are merged.
    call_check(x,rec['ptr'])
    rows=[[]for _ in range(N)]
    for j in sorted(sum(rec['teams'],[]),key=lambda u:u.lo):
        rows[j.row].append(x[j.lo:j.hi].sum(0))
    return t.stack([r[0] if len(r)==1 else t.stack(r).sum(0) for r in rows])
