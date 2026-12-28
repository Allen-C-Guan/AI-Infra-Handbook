"""Use barriers to fix the partial order. No latency claims from forced waits."""
from threading import Event
from concurrent.futures import ThreadPoolExecutor
from pool import Pool,Busy,Failed,Obsolete,Cancelled
class Gate:
    def __init__(self):
        self.recorded=False;self.finished=False
    def ready(self):return self.recorded and self.finished
def fails(error,fn):
    try:fn()
    except error:return error.__name__
    raise AssertionError(error)
def pressure():
    p=Pool(128)
    def new(k):return p.fetch(0,k,48,16,lambda:bytes([ord(k)])*48)
    a,b=new('A'),new('B')
    record=[p.view()]
    edge=Gate()
    fails(ValueError,lambda:b.release(edge))
    edge.recorded=True;b.release(edge)
    record.append(p.view())
    fails(Busy,lambda:new('C'))
    record.append(p.view())
    edge.finished=True
    c=new('C')
    assert a.value()[0]==65 and c.value()[0]==67
    record.append(p.view())
    c.release();a.release()
    fails(ValueError,lambda:a.release())
    fails(Busy,lambda:p.fetch(0,'huge',128,1,lambda:b'never'))
    record.append(p.view())
    assert record[-1]['removed']==['B']
    return record
def one(kind):
    p=Pool(160)
    owner_cancel=Event();peer_cancel=Event();entered=Event();let_go=Event()
    def build():
        tmp=bytearray(48)
        tmp[0]=7
        entered.set()
        if not let_go.wait(15):raise TimeoutError()
        if kind=='failed':raise ArithmeticError()
        tmp[47]=9
        return bytes(tmp)
    def ask(cancel):
        try:return p.fetch(0,'A',48,16,build,cancel)
        except (Cancelled,Failed,ArithmeticError,Obsolete)as e:return type(e).__name__
    with ThreadPoolExecutor(max_workers=3)as workers:
        boss=workers.submit(ask,owner_cancel)
        try:
            assert entered.wait(5)
            follower=workers.submit(ask,peer_cancel)
            with p.cv:assert p.cv.wait_for(lambda:p.stats['joined']==1,timeout=5)
            during=p.view()
            assert not follower.done()
            # An unrelated key may complete while the owner is outside the lock.
            other=p.fetch(0,'D',16,0,lambda:bytes(16));other.release()
            if kind=='peer':
                peer_cancel.set()
                assert follower.result(timeout=4)=='Cancelled'
            if kind=='owner':owner_cancel.set()
            if kind=='rotate':
                assert p.rotate()==1
                assert follower.result(timeout=5)=='Obsolete'
                new=p.fetch(1,'A',48,16,lambda:b'N'*48)
                assert new.value()[0]==78;new.release()
            middle=p.view()
        finally:let_go.set()
        a,b=boss.result(timeout=5),follower.result(timeout=5)
        def label(v):
            if isinstance(v,str):return v
            assert v.value()[0]==7 and v.value()[47]==9
            return 'whole'
        answer=[label(a),label(b)]
        if kind=='same':assert a.value() is b.value()
        settled=p.view()
        for v in (a,b):
            if not isinstance(v,str):v.release()
    retry=p.fetch(p.epoch,'A',48,16,lambda:b'R'*48)
    tail=retry.value()[-1]
    retry.release()
    return dict(during=during,middle=middle,settled=settled,answer=answer,tail=tail,final=p.view())
def all_races():
    x={k:one(k)for k in ('same','peer','failed','owner','rotate')}
    assert [a['answer']for a in x.values()]==[['whole','whole'],['whole','Cancelled'],['ArithmeticError','Failed'],['Cancelled','Failed'],['Obsolete','Obsolete']]
    assert [a['tail']for a in x.values()]==[9,9,82,82,78]
    return dict(pressure=pressure(),concurrent=x)
if __name__=='__main__':
    import json,sys
    data=all_races()
    for i in range(7):assert data==all_races()
    with open(sys.argv[1],'x')as f:json.dump(data,f,indent=1)
