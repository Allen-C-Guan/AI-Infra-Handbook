"""A single-owner, single-process batch service. One outstanding decision per room.
The executor can run asynchronously; mailbox transitions here are serialized.
This bounded experiment retains terminal tickets for the life of the service.
"""
from dataclasses import dataclass
from collections import deque
from pathlib import Path
import sys,json,hashlib

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/advanced/L23.json'

@dataclass(frozen=True)
class Request:
    room:int
    episode:int
    step:int
    version:int
    seed:int
    expires:int
    payload:bytes
    @property
    def key(self):return (self.room,self.episode,self.step)

@dataclass
class Ticket:
    req:Request
    state:str='waiting'
    result:bytes|None=None

class Service:
    def __init__(self,version=7):
        self.version=version
        self.cursor={}
        self.ledger={}
        self.fifo=deque()
        self.applied=[]
    def reset(self,i):
        epoch,step=self.cursor.get(i,(-1,0))
        self.cursor[i]=(epoch+1,0)
        old=self.ledger.get((i,epoch,step))
        if old:self.cancel(old.req.key)
    def submit(self,r,now):
        if not isinstance(r.payload,bytes):raise TypeError('need immutable input')
        if r.key in self.ledger:
            saved=self.ledger[r.key]
            if saved.req!=r:raise ValueError('same identity with different intent')
            return saved
        if self.cursor.get(r.room)!=(r.episode,r.step):raise ValueError('stale or future')
        if self.version!=r.version:raise ValueError('wrong version')
        t=self.ledger[r.key]=Ticket(r)
        if now>=r.expires:t.state='expired'
        else:self.fifo.append(r.key)
        return t
    def cancel(self,key):
        t=self.ledger[key]
        if t.state in ('waiting','running','ready'):
            t.state='cancelled'
            t.result=None
    def take(self,n,now):
        batch=[]
        while len(batch)<n and self.fifo:
            t=self.ledger[self.fifo.popleft()]
            if t.state!='waiting':continue
            if now>=t.req.expires:t.state='expired'
            else:
                t.state='running'
                batch.append(t.req)
        return batch
    def receive(self,batch,replies,now):
        # Executor returns (key, version, bytes). Check the whole batch before publishing any row.
        keys=[k for k,v,y in replies]
        if len(keys)!=len(batch) or set(keys)!={r.key for r in batch}:
            raise ValueError('incomplete or conflicting keys')
        if any(v!=self.ledger[k].req.version or not isinstance(y,bytes) for k,v,y in replies):
            raise ValueError('version or representation')
        for k,v,y in replies:
            t=self.ledger[k]
            if t.state!='running':continue
            if now>=t.req.expires:t.state='expired'
            else:t.state,t.result='ready',y
    def apply(self,key,now):
        t=self.ledger[key]
        r=t.req
        if t.state!='ready':return None
        if now>=r.expires:
            t.state,t.result='expired',None
            return None
        if self.cursor.get(r.room)!=(r.episode,r.step):return None
        t.state='used'
        self.applied.append(key)
        self.cursor[r.room]=(r.episode,r.step+1)
        return t.result

def exercise():
    s=Service()
    for i in range(2):s.reset(i)
    a,b=[Request(i,0,0,7,i,90,bytes([i])) for i in range(2)]
    ta=s.submit(a,0)
    tb=s.submit(b,2)
    assert s.submit(a,3) is ta
    try:s.submit(Request(0,0,0,7,9,90,b'changed'),4)
    except ValueError:pass
    else:raise AssertionError('conflicting retry accepted')
    first=s.take(2,10)
    assert first==[a,b]
    fa=(a.key,7,b'left')
    fb=(b.key,7,b'right')
    rejected=0
    for rows in [[fb],[fa,fa],[fa,(b.key,8,b'right')]]:
        try:s.receive(first,rows,30)
        except ValueError:rejected+=1
        assert ta.state==tb.state=='running'
    s.receive(first,[fb,fa],31)
    assert s.apply(a.key,32)==b'left'
    assert s.submit(a,33) is ta and s.apply(a.key,34) is None
    assert s.apply(b.key,91) is None
    s.reset(1)
    c=Request(1,1,0,7,2,190,b'one')
    d=Request(0,0,1,7,3,105,b'two')
    tc=s.submit(c,92)
    td=s.submit(d,92)
    second=s.take(2,94)
    s.reset(1)
    s.receive(second,[(c.key,7,b'old'),(d.key,7,b'next')],106)
    assert s.apply(c.key,107) is s.apply(d.key,107) is None
    e=Request(1,2,0,7,5,130,b'three')
    te=s.submit(e,110)
    s.cancel(e.key)
    assert not s.take(1,111)
    states=[t.state for t in (ta,tb,tc,td,te)]
    assert states==['used','expired','cancelled','expired','cancelled']
    assert s.applied==[a.key] and rejected==3
    return dict(states=states,applied=[list(k) for k in s.applied],malformed=rejected,
                returned_order=[fb[2].decode(),fa[2].decode()],accepted=ta.result.decode())

if __name__=='__main__':
    r=exercise()
    if '--records' in sys.argv:assert json.loads(OUT.read_text())==r
    else:OUT.write_text(json.dumps(r,indent=2)+'\n')
    print(r)
