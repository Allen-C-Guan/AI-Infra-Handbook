"""Three logical trajectories, two execution slots and a failure-injection driver."""
from store import *
import sys
from pathlib import Path
import numpy as np
a=Key('A',0);b=Key('A',1);c=Key('B',0)
keys=(a,b,c)
schedules={
 'plain':[(a,b),(a,b),(a,b),(a,b),(c,None)],
 'move':[(a,b),(c,a),(b,a),(b,a),(b,None)],
 'back':[(b,a),(c,b),(a,b),(a,b),(a,None)]}
def config(seed):
    return (Request('A','two-field','r1',(8.,0.),(0,1),4,seed),
            Request('B','two-field','r1',(3.,0.),(0,),1,seed,deadline=2))
def draw(seed,key,frame,sub,variant=0):
    place=[seed,ord(key.rid),key.member,frame,sub,variant]
    return int(np.random.Generator(np.random.PCG64(np.random.SeedSequence(place))).integers(-4,5))

class Driver:
    def __init__(self,path,seed):
        path.mkdir(exist_ok=True)
        self.db=DB(path,config(seed))
        self.seed=seed;self.rounds=[];self.slots=[0,0]
    def start(self,key,slot,mode='key',span=None,attempt=False):
        db=self.db
        lease=db.borrow(key,slot);s=db.state(key)
        who=key;frame=s.frame+1;variant=lease.attempt if attempt else 0
        if mode=='slot':
            self.slots[slot]+=1
            # For a fair initial pair, use each slot's ORIGINAL member stream.
            who=(a,b)[slot];frame=self.slots[slot]
        rng=tuple(draw(self.seed,who,frame,j,variant)for j in [0,1])
        return StepInput(lease,s,rng,s.span if span is None else span,'r1')
    def evaluate(self,item,accept=True,drop=False):
        s=item.state;u,z=item.random
        v=((0 if drop else s.v)+u+z)/2
        x=s.x+v*item.span
        l=item.lease
        out=StepResult((x,v),accept,Sign(l,'computed').mark(),1,x if accept else None)
        return Commit(l,(*l.key,l.base+1),out)
    def release(self,item):
        return self.db.release(item.lease,Sign(item.lease,'copied').mark())
    def do(self,key,slot,mode='key',cut=None):
        x=self.start(key,slot,mode)
        y=self.evaluate(x,drop=(mode=='forget'and key==b and x.state.frame==1))
        result=self.db.finish(x,y,cut)
        assert result=='ok' and self.release(x)
        ack=self.db.send(cut)
        self.rounds.append([key.tag,x.state.frame+1,slot,x.lease.attempt,list(x.random),list(y.result.candidate),ack])
    def fill(self,schedule,mode='key',cut=None):
        for pair in schedules[schedule]:
            for slot,key in enumerate(pair):
                if key is None or self.db.state(key).frame>=self.db.requests[key.rid].frames:continue
                stop=cut if key==b and self.db.state(b).frame==1 else None
                self.do(key,slot,mode,stop)
        for key in keys:
            while self.db.state(key).frame<self.db.requests[key.rid].frames:self.do(key,0,mode)
        assert len(self.db.visible())==9 and not self.db.pending()
        return dict(frames=self.db.visible(),issued=self.rounds)
def run(path,seed,schedule,mode='key'):
    d=Driver(path,seed);report=d.fill(schedule,mode);d.db.close()
    return report
def faults(path,seed):
    d=Driver(path,seed);db=d.db;events=[]
    def tryit(x,y,want):
        response=db.finish(x,y);assert response==want,(response,want)
        events.append([x.lease.key.tag,x.lease.attempt,response,*db.state(x.lease.key)[:3],db.pending()])
    first=d.start(a,0,span=2)
    refused=d.evaluate(first,False)
    tryit(first,refused,'retry')
    assert d.release(first)
    second=d.start(a,0)
    assert second.random==first.random
    good=d.evaluate(second);good.result.event.finished=False
    tryit(second,good,'wait')
    tryit(first,d.evaluate(first),'old')
    tryit(second,good._replace(address=('A',1,1)),'wrong')
    good.result.event.finished=True
    tryit(second,good,'ok')
    tryit(second,good,'old')
    assert not db.release(second.lease,good.result.event)
    late=Sign(second.lease,'copied');assert not db.release(second.lease,late)
    try:d.start(b,0)
    except ValueError:pass
    else:raise AssertionError()
    assert db.release(second.lease,late.mark())
    new=d.start(b,0)
    assert not db.release(second.lease,late)
    tryit(second,good,'old')
    assert db.invalidate(new.lease,cancel=True)==1
    tryit(new,d.evaluate(new),'old')
    assert d.release(new)
    try:d.start(b,1)
    except ValueError:pass
    else:raise AssertionError()
    z=d.start(c,0)
    assert db.invalidate(z.lease)==1
    other=d.start(c,1)
    tryit(z,d.evaluate(z),'old')
    assert d.release(z)
    tryit(other,d.evaluate(other),'ok')
    assert d.release(other)
    assert all(row[-1] for row in db.send())
    out=dict(events=events,visible=db.visible(),retry=[list(first.random),list(second.random)],
             changed=[[draw(seed,a,1,i,j)for i in (0,1)]for j in (1,2)])
    # Recreate an acknowledgement loss and a conflicting remote payload in a test DB.
    with db.writer as w:w.execute("UPDATE pending SET acked=0 WHERE rid='A'")
    with db.reader as r:r.execute("UPDATE received SET payload='{}' WHERE rid='A'")
    try:db.send()
    except ValueError:out['conflict']='blocked'
    else:raise AssertionError()
    assert db.pending()==1
    db.close()
    try:DB(path,[config(seed)[0].__class__(**{**asdict(config(seed)[0]),'version':'r2'}),config(seed)[1]])
    except ValueError:out['wrong_version']='blocked'
    else:raise AssertionError()
    return out

def restart(path,seed):
    d=Driver(path,seed);db=d.db
    old=dict(visible=len(db.visible()),pending=db.pending(),frame=db.state(b).frame,attempt=db.state(b).attempt)
    resent=db.send()
    # Queue order and physical assignments change after restart. Only visit missing frame numbers.
    reverse=[(c,None),(a,b),(a,b),(a,b),(a,b)]
    for j,pair in enumerate(reverse):
        for slot,key in enumerate(pair):
            if key and db.state(key).frame<(1 if key==c else j):d.do(key,slot)
    report=dict(old=old,resent=resent,issued=d.rounds,frames=db.visible())
    assert len(report['frames'])==9 and not db.pending()
    db.close()
    return report
if __name__=='__main__':
    path,seed,cut=sys.argv[1:]
    if cut not in ('before','after','ack'):raise ValueError(cut)
    Driver(Path(path),int(seed)).fill('move',cut=cut)
    raise AssertionError('missed cut')
