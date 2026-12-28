"""One coordinator. A worker returns private values and never opens the database."""
from control import Requests, Choose, Storage, sent_address
from resources import Plans, Memory
from protocol import *
from time import perf_counter_ns as now
from concurrent.futures import ThreadPoolExecutor
from threading import Event

class Runtime:
    def __init__(self,jobs,adapters,policy='step',trace=True,path=None):
        self.log=Log(trace);self.desk=Requests(jobs,adapters);self.choose=Choose(policy)
        self.mem=Memory(self.log);self.plans=Plans(self.log)
        self.store=Storage(self.desk,self.log,path)
        self.times={};self.arrivals={};self.select_ns=[];self.waves=[]
    def issue(self,batch,offset=0):
        steps=[]
        for i,k in enumerate(batch):
            if k is None:
                steps.append(None)
                continue
            l,s=self.store.borrow(k,i+offset,self.mem)
            r=self.desk.request(k);port=self.desk.ports[r.model]
            item=prepare(l,s,port.draw(r,l),self.desk.gates[k])
            self.log.emit('read',l,input=item.input_hash,draw=item.random,values=s.values,
                          span=item.span,clock=s.clock,plan=item.plan)
            steps.append(item)
        live=[s for s in steps if s];sig=live[0].plan
        if any(s.plan!=sig for s in live):raise RuntimeError('gate lost')
        port=self.desk.ports[sig[0]]
        p=port.plan(sig,len(batch))
        leases=[s.lease for s in live]
        token=self.plans.take(p,leases)
        if token is None:
            for l in leases:
                self.store.revoke(l)
                assert self.mem.give(l,immediate(l,'last-read'))
            return None
        return port,p,steps,token
    def finish(self,item,answers,cut=None):
        port,p,steps,token=item
        if [s for s in steps if s]!=[s for s,r,f in answers]:raise RuntimeError('response mismatch')
        leases=[];fences=[]
        for s,result,last in answers:
            l=s.lease
            self.log.emit('candidate',l,input=s.input_hash,ready=result.event.ready(),decision=result.verdict,
                          isolated=last.ready())
            decision=self.store.decide(s,envelope(s,result),self.mem,cut)
            if decision!=result.verdict:raise RuntimeError(decision)
            assert self.mem.give(l,last)
            leases.append(l);fences.append(last)
        assert self.plans.put(token,leases,fences)
        self.deliver(cut)
    def deliver(self,cut=None):
        for row in self.store.pending():
            self.store.send_one(row,cut)
            self.times[sent_address(row[:3])]=now()
    def wave(self,cut=None):
        db=self.store
        intro=now()
        stats=db.all();ready=self.desk.ready(db.tick,stats)
        for k in ready:self.arrivals.setdefault(k.rid,intro)
        a=now()
        batch=self.choose.select(ready,stats,self.desk,db.tick)
        self.select_ns.append(now()-a)
        if not batch:return False
        rows=[k.name if k else None for k in batch];self.waves.append(rows)
        self.log.emit('choose',tick=db.tick,ready=[k.name for k in ready],rows=rows,
                      age={k.name:db.tick-self.choose.waiting[k]for k in ready})
        item=self.issue(batch)
        if item is None:raise RuntimeError('backpressure')
        port,p,steps,_=item
        self.finish(item,port.run(p,steps,self.log),cut)
        db.end_round()
        self.choose.finish(batch,db.tick)
        return True
    def complete(self):
        acked=self.store.acked()
        cancelled={k for k,s in self.store.all().items()if s.cancelled}
        return {rid:self.desk.complete(rid,acked,cancelled) for rid in self.desk.by}
    def execute(self,cut=None):
        self.deliver()
        for _ in range(128):
            if not self.wave(cut):
                if 'pending' not in self.complete():break
                if any(self.desk.request(k).arrival>self.store.tick for k in self.desk.gates):
                    self.store.end_round()
                else:raise RuntimeError('stalled')
        else:raise RuntimeError('attempt budget reached')
        return now()
    def report(self):
        assert not self.mem.now and not self.plans.uses
        return dict(log=self.log.items,frames=self.store.frames(),waves=self.waves,peak=self.mem.peak,
                    states={k.name:s._asdict()for k,s in self.store.all().items()},status=self.complete())
    def close(self):self.store.close()

def overlap(rt,key):
    """Hold a real completed host future at a gate. One separate worker row."""
    item=rt.issue([key],2)
    port,p,steps,_=item
    arrived=Event();release=Event()
    def work():
        answers=port.run(p,steps,Log(False))
        arrived.set()
        if not release.wait(60):raise RuntimeError('handoff expired')
        return answers
    with ThreadPoolExecutor(max_workers=1)as q:
        future=q.submit(work)
        try:
            if not arrived.wait(60):raise RuntimeError('worker failed')
            rt.log.emit('private',steps[0].lease)
            assert not future.done()
            assert rt.wave()
            assert rt.store.state(key).active
        finally:release.set()
        rt.finish(item,future.result())
    rt.execute()
    return rt.report()
