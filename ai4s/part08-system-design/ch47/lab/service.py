"""Arrival and authority stay on a single writer. All adapters work outside it."""
if not __debug__:raise RuntimeError('assertions required')
from adapters import *
from resources import Memory
from queue import SimpleQueue
from concurrent.futures import ThreadPoolExecutor
from threading import Event

class Executor:
    def __init__(self,dev,limit=288):
        self.t=ThreadPoolExecutor(max_workers=1)
        self.q=SimpleQueue();self.pending=set();self.uid=0
        self.engine=self.t.submit(Engine,dev,limit).result()
    def call(self,f,*args):return self.t.submit(f,*args).result()
    def submit(self,steps,aux,fast,gate=None):
        self.uid+=1;n=self.uid
        self.pending.add(n)
        def work():
            value=self.engine.calculate(steps,aux,fast)
            if gate:
                gate[0].set()
                if not gate[1].wait(15):raise TimeoutError('return gate')
            return value
        task=self.t.submit(work)
        task.add_done_callback(lambda f:self.q.put((n,f)))
        return n
    def pop(self):
        n,f=self.q.get(timeout=180)
        self.pending.remove(n)
        return n,f.result()
    def close(self):
        self.t.shutdown()
        assert not self.pending and self.q.empty()

# Charge packed FP32 input and the private response. Keep library scratch and SQL separate.
def charge(sig):
    k=sig[0]
    return 4*(WIDTH[k]+dict(weather=N,mesh=N,force=9,adaptive=2,**{'two-field':2})[k])
class Budget:
    def __init__(self,cap):
        self.cap=cap;self.used=0;self.live={};self.peak=0
    def take(self,ticket,n):
        if ticket in self.live:raise ValueError('already held')
        if self.used+n>self.cap:return False
        self.used+=n;self.live[ticket]=n
        self.peak=max(self.peak,self.used)
        return True
    def release(self,k,actual):
        n=self.live.pop(k);self.used-=n
        assert self.used==sum(self.live.values())
        return n==actual

class Policy:
    def __init__(self,name,cap):
        self.mode=name;self.since={};self.prev=[];self.cap=cap
        if name not in ('fixed','fill','budget','accelerated'):raise ValueError(name)
    def issue(self,ready,states,desk,tick):
        self.since={k:self.since.get(k,max(tick,desk.request(k).arrival))for k in ready}
        continuing=[k for k in self.prev if k in ready]
        def order(k):
            r=desk.request(k)
            if self.mode in ('fixed','fill'):return (int(k not in continuing),r.arrival,k)
            if tick-self.since[k]>=3:return (0,self.since[k],r.deadline,k)
            return (1,r.deadline,self.since[k],r.frames-states[k].version,k)
        if self.mode=='fixed' and continuing:
            pick=[k if k in ready else None for k in self.prev]
        else:
            options=sorted(ready,key=order)
            if not options:return [],[]
            sig=desk.gates[options[0]]
            width=min(2,self.cap//charge(sig))
            if not width:raise MemoryError('no single row fits')
            pick=[k for k in options if desk.gates[k]==sig][:width]
            if set(pick)==set(self.prev):pick=self.prev[:]
            pick+=[None]*(width-len(pick))
        lead=next(k for k in pick if k is not None)
        waits=[]
        for k in ready:
            if k in pick:self.since[k]=tick+1
            else:waits.append([k.name,tick-self.since[k],
                'different signature'if desk.gates[k]!=desk.gates[lead]else
                'held cohort'if self.mode=='fixed'and continuing else 'budget'if len(pick)<2 else 'rank'])
        self.prev=pick[:]
        return pick,waits

class Service:
    def __init__(self,work,worker,mode,cap=512,path=None,trace=False,stale=''):
        self.work=work;self.worker=worker;self.mode=mode;self.log=Log(trace)
        self.desk=Requests(work,catalog_ports())
        self.db=Storage(self.desk,self.log,path)
        self.mem=Memory(self.log,2);self.budget=Budget(cap);self.pick=Policy(mode,cap)
        self.inputs=Inputs(stale);self.tickets={}
        self.waves=[];self.admit={};self.stamps={};self.order=[];self.routes=Counter()
        self.sent=0;self.copied=0;self.empty=0;self.wait=0;self.slotmap={};self.swaps=0
    def start(self,keys,under=0,gate=None):
        active=[k for k in keys if k];sig=self.desk.gates[active[0]]
        if any(self.desk.gates[k]!=sig for k in active):raise ValueError('incompatible batch')
        cost=charge(sig)*len(keys)
        uid=self.worker.uid+1
        if uid in self.tickets or under<0 or under>=cost:raise ValueError("invalid ticket")
        if not self.budget.take(uid,cost-under):raise MemoryError('budget occupied')
        steps=[];aux=[];versions=[];borrowed=[]
        try:
            for slot,k in enumerate(keys):
                if k is None:steps.append(None);aux.append(());continue
                l,s=self.db.borrow(k,slot,self.mem)
                borrowed.append(l)
                z,data,ver=self.inputs.read(self.desk.request(k),l)
                steps.append(prepare(l,s,z,sig));aux.append(data);versions.append(ver)
                if slot in self.slotmap and self.slotmap[slot]!=k:self.swaps+=1
                self.slotmap[slot]=k
            if under:
                # The packed sizes have now been checked, before any device work.
                raise MemoryError('underestimate')
            assert self.worker.submit(steps,aux,self.mode=='accelerated',gate)==uid
        except BaseException:
            for l in borrowed:
                self.db.revoke(l)
                assert self.mem.give(l,immediate(l,'last-read'))
            self.budget.release(uid,cost-under)
            raise
        self.tickets[uid]=(steps,cost,versions)
        return uid
    def deliver(self,cut=None):
        for row in self.db.pending():
            self.db.send_one(row,cut)
            self.stamps[sent_address(row[:3])]=now()
    def finish(self,cut=None):
        uid,(items,meta)=self.worker.pop()
        if cut=='candidate':os._exit(70)
        steps,cost,versions=self.tickets.pop(uid)
        live=[s for s in steps if s]
        assert [s for s,m,e in items]==live
        verdict=[]
        for s,m,e in items:
            k=s.lease.key
            if m.result.verdict=='accept':
                r=self.desk.request(k)
                if len(m.result.publish)!=dict(force=5,weather=N,mesh=N).get(r.model,1):raise ValueError('bad output')
                if r.model=='adaptive' and s.state.clock+m.result.advance!=.5*(s.lease.base+1):raise ValueError('time')
            ans=self.db.decide(s,m,self.mem,cut)
            verdict.append(ans)
            if ans=='accept':self.order.append([k.name,s.lease.base+1,s.lease.slot])
            assert self.mem.give(s.lease,e)
        assert self.budget.release(uid,meta['bytes']+meta['copy'])
        self.sent+=meta['bytes'];self.copied+=meta['copy']
        self.routes[meta['mode']]+=1
        self.deliver(cut)
        return items,verdict,dict(**meta,versions=versions)
    def execute(self,cut=None):
        self.deliver()
        while True:
            t0=self.db.tick
            if t0>100:raise RuntimeError('not making progress')
            ts=now()
            for r in self.work:
                if r.arrival<=t0:self.admit.setdefault(r.rid,ts)
            states=self.db.all()
            ready=self.desk.ready(t0,states)
            keys,waits=self.pick.issue(ready,states,self.desk,t0)
            if not keys:
                if any(r.arrival>t0 for r in self.work):
                    self.db.end_round();continue
                break
            self.empty+=keys.count(None);self.wait=max([self.wait,*[w[1]+1 for w in waits]])
            self.start(keys)
            items,res,meta=self.finish(cut)
            assert all(k in ('accept','reject')for k in res)
            if self.log.on:self.waves.append(dict(round=t0,slots=[k.name if k else None for k in keys],
                      waits=waits,verdict=res,meta=meta))
            self.db.end_round()
        end=now()
        assert not self.tickets and not self.mem.now and self.budget.used==0 and not self.db.pending()
        assert all(self.desk.complete(r.rid,self.db.acked(),set())=='delivered'for r in self.work)
        return end
    def report(self,t0,end):
        def us(t):return (t-t0)*.001
        marks={k:us(v)for k,v in self.stamps.items()}
        start={k:us(v)for k,v in self.admit.items()}
        groups={}
        for r in self.work:
            times=[marks[sent_address(a)]-start[r.rid]for a in r.expected()]
            groups[r.rid]=[min(times),max(times)]
        return dict(admitted=start,confirmed=marks,requests=groups,tail=max(t[1]for t in groups.values()),
                    elapsed=us(end),first=min(marks.values()),fps=len(self.order)*1e6/us(end),
                    sent=self.sent,copy=self.copied,peak=self.budget.peak,rows=self.mem.peak,swaps=self.swaps,
                    empty=self.empty,longest=self.wait,waves=sum(self.routes.values()),routes=dict(self.routes))
    def close(self):self.db.close()
