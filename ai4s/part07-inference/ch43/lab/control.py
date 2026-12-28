"""Single-coordinator control path. Calls are serialized even when completions are out of order."""
from protocol import *
import sqlite3,os

class Requests:
    def __init__(self,jobs,adapters):
        self.by={};self.gates={};self.ports=adapters
        for r in jobs:
            if not r.rid or r.rid in self.by or not r.members or len(set(r.members))!=len(r.members):
                raise ValueError('duplicate or missing identity')
            if len(r.rid)!=1 or not all(isinstance(m,int)and m>=0 for m in r.members):raise ValueError('identity')
            if r.frames<1 or r.span<=0 or r.deadline<r.arrival or r.arrival<0:raise ValueError('bounds')
            if r.model not in adapters:raise ValueError('unknown model')
            adapter=adapters[r.model]
            adapter.validate(r)
            self.by[r.rid]=r
            for k in r.keys():self.gates[k]=(r.model,r.version,r.precision,r.derivative,adapter.schema)
    def request(self,k):return self.by[k.rid]
    def complete(self,rid,acknowledged,cancelled):
        r=self.by[rid]
        if any(k in cancelled for k in r.keys()):return 'cancelled'
        return 'delivered' if r.expected()<=acknowledged else 'pending'
    def ready(self,now,states):
        return [k for k,s in states.items()if self.request(k).arrival<=now and not s.cancelled and
                not s.active and s.version<self.request(k).frames]

class Choose:
    def __init__(self,policy):
        if policy not in ('serial','fixed','step'):raise ValueError('unknown policy')
        self.policy=policy
        self.waiting={};self.previous=[]
    def select(self,ready,states,desk,now,capacity=2):
        self.waiting={k:self.waiting.get(k,desk.request(k).arrival)for k in ready}
        cont=[k for k in self.previous if k in ready]
        if self.policy in ('serial','fixed')and cont:
            # Keep the open cohort, including empty rows already finished.
            return [k if k in ready else None for k in self.previous]
        def priority(k):
            r=desk.request(k);w=now-self.waiting[k]
            if self.policy=='step':
                if w>=1:return (0,self.waiting[k],r.deadline,r.arrival,k)
                return (1,r.frames-states[k].version,r.deadline,r.arrival,k)
            return (1,r.arrival,k)
        ordered=sorted(ready,key=priority)
        if not ordered:return []
        compatible=desk.gates[ordered[0]]
        picked=[k for k in ordered if desk.gates[k]==compatible][:(1 if self.policy=='serial'else capacity)]
        if set(picked)==set(self.previous):picked=self.previous[:]
        return picked
    def finish(self,batch,now):
        self.previous=batch[:]
        for k in batch:
            if k is not None:self.waiting[k]=now

def sent_address(a):return f'{a[0]}{a[1]}/{a[2]}'
class Storage:
    """A single local writer and an independent destination. Files or two isolated memory databases."""
    def __init__(self,desk,log,path=None):
        self.log=log;self.desk=desk
        if path is not None:path.mkdir(exist_ok=True)
        def connect(k):
            db=sqlite3.connect(path/(k+'.db')if path else ':memory:')
            db.execute('PRAGMA synchronous=FULL')
            if path:db.execute('PRAGMA journal_mode=DELETE')
            return db
        self.db=connect('service');self.dest=connect('receiver')
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS journal(
          rid TEXT,member INTEGER,ver INTEGER,attempt INTEGER,active INTEGER,cancelled INTEGER,
          clock REAL,state TEXT,h TEXT,span REAL,PRIMARY KEY(rid,member));
        CREATE TABLE IF NOT EXISTS meta(contract TEXT,round INTEGER);
        CREATE TABLE IF NOT EXISTS outbox(
          rid TEXT,member INTEGER,frame INTEGER,body TEXT,ack INTEGER,PRIMARY KEY(rid,member,frame));
        """)
        self.dest.execute("""CREATE TABLE IF NOT EXISTS received(
          rid TEXT,member INTEGER,frame INTEGER,body TEXT,PRIMARY KEY(rid,member,frame))""")
        signature=wire({k:asdict(r)for k,r in desk.by.items()})
        meta=self.db.execute('SELECT * FROM meta').fetchone()
        if meta is not None and meta[0]!=signature:
            self.close()
            raise ValueError('different contract')
        with self.db as cx:
            if meta is None:
                cx.execute('INSERT INTO meta VALUES(?,0)',(signature,))
                for k in desk.gates:
                    r=desk.request(k)
                    cx.execute('INSERT INTO journal VALUES(?,?,0,0,0,0,0,?,?,?)',
                               (*k,wire(r.initial),r.origin(k),r.span))
            # Previous process must have exited. Never roll back the attempt counter.
            cx.execute('UPDATE journal SET active=0')
        self.tick=meta[1] if meta else 0
        self.log.emit('open',tick=self.tick,restart=meta is not None,contract=digest(signature))
    def close(self):
        self.db.close();self.dest.close()
    def end_round(self):
        self.tick+=1
        with self.db as c:c.execute('UPDATE meta SET round=?',(self.tick,))
    def state(self,k):
        v,n,b,x,t,y,h,dt=self.db.execute('SELECT ver,attempt,active,cancelled,clock,state,h,span FROM journal WHERE rid=? AND member=?',k).fetchone()
        return State(v,t,tuple(json.loads(y)),h,dt,n,bool(b),bool(x))
    def all(self):return {k:self.state(k) for k in self.desk.gates}
    def borrow(self,k,slot,memory):
        s=self.state(k)
        if k not in self.desk.ready(self.tick,{k:s}):raise ValueError('cannot issue')
        l=memory.claim(k,s.version,s.attempt+1,slot)
        try:
            with self.db as c:
                q=c.execute('''UPDATE journal SET attempt=?,active=1 WHERE rid=? AND member=?
                           AND ver=? AND attempt=? AND active=0 AND cancelled=0''',
                            (l.generation,*k,l.base,s.attempt))
                if q.rowcount!=1:raise RuntimeError('failed lease')
        except BaseException:
            memory.give(l,immediate(l,'last-read'))
            raise
        self.log.emit('lease',l,tick=self.tick,source=s.history)
        return l,self.state(k)
    def revoke(self,l,cancel=False):
        with self.db as c:
            q=c.execute('''UPDATE journal SET active=0,cancelled=? WHERE rid=? AND member=?
                       AND active=1 AND ver=? AND attempt=?''',(int(cancel),*l.key,l.base,l.generation))
        self.log.emit('cancel'if cancel else 'revoke',l,affected=q.rowcount)
        return q.rowcount


    def decide(self,step,msg,memory,cut=None):
        l=step.lease;r=msg.result;e=r.event
        def drop(reason):
            self.log.emit('drop',l,reason=reason)
            return reason
        if msg.lease!=l or msg.address!=(*l.key,l.base+1) or msg.input_hash!=step.input_hash:
            return drop('message')
        if e.lease!=l or e.role!='produced' or not e.ready():return drop('event')
        if not memory.owns(l):return drop('slot')
        with self.db as c:
            c.execute('BEGIN IMMEDIATE')
            s=self.state(l.key)
            if (s.cancelled or not s.active or s.version!=l.base or s.attempt!=l.generation):
                return drop('obsolete')
            if step!=prepare(l,s,step.random,self.desk.gates[l.key]):return drop('input')
            if not math.isfinite(r.next_span) or r.next_span<=0:return drop('span')
            accept=r.verdict=='accept'
            if accept:
                if (len(r.values)!=len(s.values)or not all(map(math.isfinite,r.values+r.publish))
                    or not r.publish or not math.isfinite(s.clock+r.advance) or r.advance<=0):
                    return drop('payload')
            elif (r.verdict not in ('reject','failed') or r.publish or r.advance!=0 or r.values!=s.values
                  or (r.verdict=='failed' and r.next_span!=s.next_span)):return drop('invalid retry')
            v=s.version+int(accept)
            h=digest([s.history,v,*step.random,*r.values])if accept else s.history
            q=c.execute('''UPDATE journal SET ver=?,clock=?,state=?,h=?,span=?,active=0
                        WHERE rid=? AND member=? AND ver=? AND attempt=? AND active=1 AND cancelled=0''',
                        (v,s.clock+r.advance,wire(r.values),h,r.next_span,*l.key,l.base,l.generation))
            if q.rowcount!=1:raise RuntimeError('lost ownership')
            if accept:
                payload=wire(dict(draw=step.random,history=h,values=r.values,output=r.publish,clock=s.clock+r.advance))
                c.execute('INSERT INTO outbox VALUES(?,?,?,?,0)',(*msg.address,payload))
                if cut=='inside':os._exit(71)
        if accept and cut=='stored':os._exit(72)
        self.log.emit(r.verdict,l,version=v,clock=s.clock+r.advance,history=h,span=r.next_span,
                      reason=r.reason,values=r.values,output=r.publish)
        return r.verdict
    def pending(self):
        return list(self.db.execute('SELECT rid,member,frame,body FROM outbox WHERE ack=0 ORDER BY rowid'))
    def acked(self):
        return set(self.db.execute('SELECT rid,member,frame FROM outbox WHERE ack=1'))
    def send_one(self,row,cut=None):
        address=row[:3];body=row[3]
        with self.dest as remote:
            added=remote.execute('INSERT OR IGNORE INTO received VALUES(?,?,?,?)',row).rowcount
            stored=remote.execute('SELECT body FROM received WHERE rid=? AND member=? AND frame=?',address).fetchone()
            if stored!=(body,):raise ValueError('conflicting replay')
        if cut=='remote':os._exit(73)
        with self.db as c:
            q=c.execute('UPDATE outbox SET ack=1 WHERE rid=? AND member=? AND frame=? AND body=?',row)
            if q.rowcount!=1:raise RuntimeError('unexpected ack')
        self.log.emit('ack',address=sent_address(address),new=added)
        return added
    def drain(self,cut=None):return [self.send_one(row,cut)for row in self.pending()]
    def frames(self):
        return {sent_address(row[:3]):json.loads(row[3])for row in self.dest.execute('SELECT * FROM received ORDER BY rowid')}
