"""One active namespace, unlimited logical keys, bounded charged bytes. All builders finish before publication."""
from collections import OrderedDict,Counter
from dataclasses import dataclass,field
from threading import Condition
class Busy(Exception):pass
class Obsolete(Exception):pass
class Cancelled(Exception):pass
class Failed(Exception):pass
@dataclass
class Entry:
    token:tuple
    data:int
    work:int
    state:str='building'
    refs:int=0
    waiting:int=0
    events:list=field(default_factory=list)
    value:object=None
    @property
    def total(self):return self.data+self.work
class Borrow:
    def __init__(self,owner,e):
        self.owner=owner;self.e=e
    def value(self):
        if self.e is None:raise ValueError('already returned')
        return self.e.value
    def release(self,done=None):
        # Caller records its last read first. A missing event means a synchronous reader.
        with self.owner.cv:
            if self.e is None:raise ValueError('already returned')
            if done is not None:
                if not done.recorded:raise ValueError('unrecorded last read')
                self.e.events.append(done)
            self.e.refs-=1
            assert self.e.refs>=0
            self.e=None
            self.owner.clean()
            self.owner.cv.notify_all()
class Pool:
    def __init__(self,budget):
        if budget<1:raise ValueError('positive byte limit')
        self.budget=budget
        self.cv=Condition()
        self.items=OrderedDict()
        self.epoch=0
        self.stats=Counter()
        self.peak=0
        self.removed=[]
    def used(self):return sum(e.total for e in self.items.values())
    def idle(self,e):return e.state=='ready'and not(e.refs or e.events or e.waiting)
    def clean(self):
        # All calls are under the same mutex. ready() only polls previously recorded events.
        for k,e in list(self.items.items()):
            e.events=[q for q in e.events if not q.ready()]
            if k[0]!=self.epoch and self.idle(e):del self.items[k]
    def rotate(self):
        with self.cv:
            self.epoch+=1
            self.clean();self.cv.notify_all()
            return self.epoch
    def view(self):
        with self.cv:
            self.clean()
            return dict(epoch=self.epoch,used=self.used(),peak=self.peak,stats=dict(self.stats),
                        removed=self.removed[:],entries=[[e.token[0],e.token[1],e.state,e.refs,e.waiting,
                          len(e.events),e.data,e.work]for e in self.items.values()])
    def make_room(self,need):
        extra=need+self.used()-self.budget
        if extra<=0:return
        victims=[]
        for key,e in self.items.items():
            if self.idle(e):
                victims.append(key);extra-=e.total
                if extra<=0:break
        if extra>0:
            self.stats['blocked']+=1
            raise Busy('no reclaimable space')
        for k in victims:
            self.removed.append(k[1]);del self.items[k]
    def fetch(self,epoch,key,data,work,build,cancel=None):
        token=(epoch,key)
        if data<=0 or work<0:raise ValueError('bad byte charge')
        def check():
            if cancel is not None and cancel.is_set():raise Cancelled()
            if self.epoch!=epoch:raise Obsolete()
        with self.cv:
            check();self.clean()
            e=self.items.get(token)
            if e is not None:
                if e.data!=data:raise ValueError('inconsistent description')
                if e.state=='building':
                    e.waiting+=1;self.stats['joined']+=1;self.cv.notify_all()
                    try:
                        while e.state=='building':
                            check()
                            self.cv.wait(.01 if cancel is not None else None)
                        check()
                        if e.state=='failed':raise Failed('owner failed')
                    finally:
                        e.waiting-=1
                        self.clean()
                else:self.stats['hits']+=1
                self.items.move_to_end(token)
                e.refs+=1
                return Borrow(self,e)
            self.make_room(data+work)
            e=Entry(token,data,work)
            self.items[token]=e
            self.peak=max(self.peak,self.used())
            self.stats['builds']+=1;self.cv.notify_all()
        try:
            value=build()
            # The synchronous builder must deliver a complete object and drop scratch before returning.
            if value is None:raise ValueError('empty build')
            with self.cv:
                check()
                e.value=value;e.work=0;e.refs=1;e.state='ready'
                self.items.move_to_end(token)
                self.cv.notify_all()
                return Borrow(self,e)
        except BaseException:
            with self.cv:
                if self.items.get(token)is e:del self.items[token]
                e.state='failed';self.stats['failed']+=1;self.cv.notify_all()
            raise
