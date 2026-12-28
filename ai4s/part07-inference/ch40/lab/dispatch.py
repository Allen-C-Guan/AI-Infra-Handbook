"""A deterministic queue with atomic ensemble admission. Integer arrival times are input."""
from dataclasses import dataclass,asdict,replace
from collections import defaultdict
import math
@dataclass(frozen=True,order=True)
class Key:
    request:str
    member:int
    @property
    def name(self):return self.request+str(self.member)
@dataclass(frozen=True)
class Member:
    key:Key
    arrival:int
    due:int
    steps:int
    width:int
    scale:int=1
    model:str='field'
    version:str='v1'
    device:str='local'
    precision:str='fp32'
    layout:str='row'
    grad:str='none'
    interface:str='next'
    calls:int=1
    def signature(self):
        return (self.model,self.version,self.device,self.precision,self.layout,self.grad,self.interface,self.calls)
def req(label,start,due,spec,**kwargs):
    return [Member(Key(label,i),start,due,n,w,s,**kwargs) for i,(n,w,s) in enumerate(spec)]
def nine():
    return req('A',0,5,[(4,2,1),(4,2,-1)])+req('B',1,2,[(1,2,2)])
def mixed():
    return (req('A',0,6,[(4,3,1),(4,3,-1)])+req('B',1,2,[(1,2,2)])+
            req('M',1,6,[(1,1,-2),(3,5,1)])+req('D',2,7,[(2,3,2)],version='v2')+
            req('F',3,9,[(2,2,-1)],calls=3)+req('G',4,5,[(1,1,1)])+
            req('X',2,12,[(1,1,1),(1,9,1)]))
def stream(count):
    return req('L',0,8,[(5,2,1)])+sum([req('S'+str(i)+'_',i+1,i+2,[(1,1,1)])for i in range(count)],[])
def compact(reverse=False):
    return req('K',0,6,[(1,1,1),(4,3,-2)][::(-1 if reverse else 1)])+req('T',1,4,[(2,2,2)])
def buckets():
    return req('C',0,8,[(1,3,1),(4,1,-1)])+req('J',1,7,[(1,2,-1)])+req('K',2,6,[(1,4,2)])
def same():
    return req('P',0,7,[(3,4,1),(3,4,-1),(3,4,2),(3,4,-2)])
policies=['fixed','fill','age']
def rounded(n,bucket):
    return 1<<(n-1).bit_length()if bucket else n

class Queue:
    # Admission uses a pre-reserved state bank and a conservative rectangular work allowance.
    def __init__(self,jobs,policy,cap=2,allowance=12,age=2,bucket=False,unit=1):
        assert policy in policies and cap>0 and unit>0
        self.cap=cap;self.allowance=allowance;self.bucket=bucket;self.unit=unit
        self.age=age*unit;self.policy=policy
        self.jobs={v.key.name:v for v in jobs}
        assert len(self.jobs)==len(jobs)
        self.group=defaultdict(list)
        for k,v in self.jobs.items():
            self.group[v.key.request].append(k)
        self.reject={};self.by={}
        for name,g in self.group.items():
            x=self.jobs[g[0]]
            assert all(self.jobs[k].arrival==x.arrival and self.jobs[k].due==x.due for k in g)
            if any(self.jobs[k].width>8 or rounded(self.jobs[k].width,bucket)>allowance for k in g):
                self.reject[name]='width'
                continue
            for k in g:
                q=self.jobs[k]
                self.by[k]=dict(ready=q.arrival*unit,first=None,begin=None,end=None,work=0,wait=0,
                        longest=0,history=[],moves=0,preempt=0,last_slot=None)
        assert sum(self.jobs[k].steps+1 for k in self.by)<=64
        self.active=set(self.by);self.prev=[];self.width=0;self.log=[]
    def remaining(self,k):
        return self.jobs[k].steps-len(self.by[k]['history'])
    def ready_time(self):return min(self.by[k]['ready']for k in self.active)
    def choose(self,now):
        wait=[k for k in self.active if self.by[k]['ready']<=now]
        incumbents=[k for k in self.prev if k in self.active]
        if self.policy=='fixed' and incumbents:
            return [k if k in self.active else None for k in self.prev],self.width
        def order(k):
            job=self.jobs[k];s=self.by[k]
            stable=(job.arrival,k)
            if self.policy=='age':
                behind=now-s['ready']
                if behind>=self.age:return (0,s['ready'],job.due,*stable)
                return (1,self.remaining(k)*job.calls,job.due,*stable)
            return (0,self.prev.index(k))if k in incumbents else (1,*stable)
        selected=[];w=0
        for k in sorted(wait,key=order):
            m=self.jobs[k]
            if selected and m.signature()!=self.jobs[selected[0]].signature():continue
            new=rounded(max(w,m.width),self.bucket)
            if new*(len(selected)+1)>self.allowance:continue
            selected.append(k);w=new
            if len(selected)==self.cap:break
        if set(selected)==set(self.prev):selected=self.prev[:]
        assert selected
        return selected,w

    def record(self,plan,width,start,end,actual=None):
        assert end>start
        live=[k for k in plan if k]
        calls=self.jobs[live[0]].calls
        assert all(self.jobs[k].signature()==self.jobs[live[0]].signature()for k in live)
        useful=sum(self.jobs[k].width for k in live)*calls
        cells=width*len(plan)*calls
        assert width*len(plan)<=self.allowance and len(plan)<=self.cap
        displaced=[]
        for k in self.prev:
            if k in self.active and k not in live:
                self.by[k]['preempt']+=1;displaced.append(k)
        moved=[];ids=[]
        for pos,k in enumerate(plan):
            if k is None:continue
            s=self.by[k];q=self.jobs[k]
            wait=start-s['ready']
            assert wait>=0
            if s['begin']is None:s['begin']=start;s['first']=end
            if s['last_slot']not in (None,pos):
                s['moves']+=1;moved.append(k)
            s['last_slot']=pos
            s['wait']+=wait;s['work']+=end-start;s['ready']=end
            s['longest']=max(s['longest'],wait)
            s['history'].append([start,end,pos,wait])
            ids.append([k,len(s['history'])])
            if self.remaining(k)==0:
                s['end']=end;self.active.remove(k)
        self.log.append(dict(begin=start,end=end,plan=plan,width=width,calls=calls,frames=ids,moves=moved,
                         useful=useful,charged=cells,displaced=displaced,probe=actual))
        self.prev=plan;self.width=width
    def report(self):
        assert not self.active
        users={}
        for rid,g in self.group.items():
            spec=self.jobs[g[0]]
            a=spec.arrival*self.unit;due=spec.due*self.unit
            if rid in self.reject:
                users[rid]=dict(arrival=a,due=due,ok=False,rejected=True)
                continue
            first=min(self.by[k]['first']for k in g)
            last=max(self.by[k]['end']for k in g)
            users[rid]=dict(arrival=a,due=due,ok=last<=due,rejected=False,first=first,last=last,latency=last-a)
            for k in g:
                m=self.by[k]
                assert m['end']-a==m['work']+m['wait']
        return dict(policy=self.policy,unit=self.unit,cap=self.cap,limit=self.allowance,bucket=self.bucket,
              age=self.age,source={k:asdict(m)for k,m in self.jobs.items()},users=users,
              rejected=self.reject,rows=self.by,batches=self.log,passed=sum(v['ok']for v in users.values()),
              useful=sum(v['useful']for v in self.log),charged=sum(v['charged']for v in self.log),
              elapsed=self.log[-1]['end']if self.log else 0)

def replay(jobs,policy,clock='unit',**config):
    q=Queue(jobs,policy,**config);now=0
    while q.active:
        now=max(now,q.ready_time())
        batch,w=q.choose(now)
        duration=1 if clock=='unit'else 1+len(batch)*w*q.jobs[next(k for k in batch if k)].calls
        q.record(batch,w,now,now+duration)
        now+=duration
    return q.report()
