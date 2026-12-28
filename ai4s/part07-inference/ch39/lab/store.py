"""Single coordinator. No multi-process ownership, no simulated wall clock in commits."""
from dataclasses import dataclass,asdict
from typing import NamedTuple
import sqlite3,hashlib,json,os
def pack(x):return json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':'))
def digest(x):return hashlib.sha256(pack(x).encode()).hexdigest()
@dataclass(frozen=True)
class Request:
    rid:str
    model:str
    version:str
    initial:tuple[float,float]
    members:tuple[int,...]
    frames:int
    seed:int
    outputs:tuple[str,...]=('field',)
    precision:str='fp32'
    derivative:str='none'
    deadline:int=9
class Key(NamedTuple):
    rid:str
    member:int
    @property
    def tag(self):return self.rid+str(self.member)
class State(NamedTuple):
    frame:int
    x:float
    v:float
    history:str
    span:int
    attempt:int
    active:int
    cancelled:int
class Lease(NamedTuple):
    key:Key
    base:int
    attempt:int
    slot:int
class StepInput(NamedTuple):
    lease:Lease
    state:State
    random:tuple
    span:int
    cache:str
class StepResult(NamedTuple):
    candidate:tuple
    accepted:bool
    event:object
    next_span:int
    output:float|None
class Commit(NamedTuple):
    lease:Lease
    address:tuple
    result:StepResult
class Sign:
    def __init__(self,lease,phase):
        self.phase=phase
        self.lease=lease
        self.recorded=False
        self.finished=False
    def mark(self):
        self.recorded=self.finished=True
        return self
    def ready(self):return self.recorded and self.finished

class DB:
    def __init__(self,folder,requests):
        self.requests={r.rid:r for r in requests}
        assert len(self.requests)==len(requests)
        self.writer=sqlite3.connect(folder/'local.db')
        self.reader=sqlite3.connect(folder/'remote.db')
        for c in (self.writer,self.reader):
            c.execute('PRAGMA synchronous=FULL')
            c.execute('PRAGMA journal_mode=DELETE')
        self.writer.executescript("""
            CREATE TABLE IF NOT EXISTS identity(info TEXT);
            CREATE TABLE IF NOT EXISTS state(
              rid TEXT, member INTEGER, frame INTEGER, x REAL, v REAL,
              history TEXT, span INTEGER, attempt INTEGER, active INTEGER,
              cancelled INTEGER, PRIMARY KEY(rid,member));
            CREATE TABLE IF NOT EXISTS pending(
              rid TEXT,member INTEGER,frame INTEGER,payload TEXT,acked INTEGER,
              PRIMARY KEY(rid,member,frame));
            """)
        self.reader.execute("""CREATE TABLE IF NOT EXISTS received(
            rid TEXT,member INTEGER,frame INTEGER,payload TEXT,PRIMARY KEY(rid,member,frame))""")
        meta=pack({q.rid:asdict(q)for q in requests})
        row=self.writer.execute('SELECT info FROM identity').fetchone()
        if row is not None and row[0]!=meta:
            self.close()
            raise ValueError('incompatible request or model')
        with self.writer as c:
            if row is None:
                c.execute('INSERT INTO identity VALUES (?)',(meta,))
                for q in requests:
                    for m in q.members:
                        c.execute('INSERT INTO state VALUES(?,?,0,?,?,?,1,0,0,0)',
                                  (q.rid,m,*q.initial,digest([asdict(q),m])))
            # Reopen only after the previous coordinator has stopped.
            c.execute('UPDATE state SET active=0')
        self.buffers={}
    def state(self,key):
        return State(*self.writer.execute('SELECT frame,x,v,history,span,attempt,active,cancelled FROM state WHERE rid=? AND member=?',key).fetchone())
    def borrow(self,key,slot):
        s=self.state(key)
        if slot not in (0,1)or slot in self.buffers:raise ValueError('buffer held')
        if s.active or s.cancelled or s.frame>=self.requests[key.rid].frames:raise ValueError('not ready')
        lease=Lease(key,s.frame,s.attempt+1,slot)
        with self.writer as c:
            c.execute('UPDATE state SET active=1,attempt=? WHERE rid=? AND member=?',(lease.attempt,*key))
        self.buffers[slot]=lease
        return lease
    def invalidate(self,lease,cancel=False):
        with self.writer as c:
            cur=c.execute('''UPDATE state SET active=0,cancelled=? WHERE rid=? AND member=?
                     AND frame=? AND attempt=? AND active=1''',(int(cancel),*lease.key,lease.base,lease.attempt))
        return cur.rowcount
    def release(self,lease,read):
        if read.phase!='copied' or read.lease!=lease or not read.ready()or self.buffers.get(lease.slot)!=lease:return False
        s=self.state(lease.key)
        if s.active and s.attempt==lease.attempt:return False
        del self.buffers[lease.slot]
        return True
    def finish(self,step,msg,cut=None):
        l=msg.lease;key=l.key;r=msg.result
        if r.event.phase!='computed' or step.lease!=l or r.event.lease!=l or msg.address!=(*key,l.base+1):return 'wrong'
        if not r.event.ready():return 'wait'
        with self.writer as c:
            c.execute('BEGIN IMMEDIATE')
            s=self.state(key)
            if (s.frame,s.attempt,s.active,s.cancelled)!=(l.base,l.attempt,1,0)or self.buffers.get(l.slot)!=l:
                return 'old'
            if s!=step.state or step.cache!=self.requests[key.rid].version:return 'wrong'
            if not r.accepted:
                if r.output is not None or r.next_span<1:return 'wrong'
                c.execute('UPDATE state SET active=0,span=? WHERE rid=? AND member=?',(r.next_span,*key))
                return 'retry'
            if r.output!=r.candidate[0] or r.next_span<1:return 'wrong'
            frame=l.base+1
            h=digest([s.history,frame,*step.random,*r.candidate])
            payload=pack(dict(x=r.output,v=r.candidate[1],draw=step.random,history=h))
            cur=c.execute('''UPDATE state SET frame=?,x=?,v=?,history=?,span=?,active=0 WHERE rid=? AND member=?
                            AND active=1 AND cancelled=0 AND frame=? AND attempt=?''',
                          (frame,*r.candidate,h,r.next_span,*key,l.base,l.attempt))
            assert cur.rowcount==1
            c.execute('INSERT INTO pending VALUES(?,?,?,?,0)',(*msg.address,payload))
            if cut=='before':os._exit(71)
        if cut=='after':os._exit(72)
        return 'ok'
    def send(self,cut=None):
        done=[]
        for row in self.writer.execute('SELECT rid,member,frame,payload FROM pending WHERE acked=0 ORDER BY rid,member,frame').fetchall():
            with self.reader as dest:
                fresh=dest.execute('INSERT OR IGNORE INTO received VALUES(?,?,?,?)',row).rowcount
                old=dest.execute('SELECT payload FROM received WHERE rid=? AND member=? AND frame=?',row[:3]).fetchone()[0]
                if row[3]!=old:raise ValueError('same address, different payload')
            if cut=='ack':os._exit(73)
            with self.writer as c:
                c.execute('UPDATE pending SET acked=1 WHERE rid=? AND member=? AND frame=?',row[:3])
            done.append([*row[:3],fresh])
        return done
    def visible(self):
        rows=self.reader.execute('SELECT * FROM received ORDER BY rid,member,frame').fetchall()
        return {r+str(m)+'/'+str(f):json.loads(v)for r,m,f,v in rows}
    def pending(self):return self.writer.execute('SELECT count(*) FROM pending WHERE acked=0').fetchone()[0]
    def close(self):
        self.writer.close();self.reader.close()
