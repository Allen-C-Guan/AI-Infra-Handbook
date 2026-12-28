"""An embedded Euler/Heun pair. Count evaluations, protect the last accepted state."""
from service import t
from dataclasses import dataclass

@dataclass(frozen=True)
class State:
    time:float
    value:t.Tensor
    h:float
    version:int=0

@dataclass(frozen=True)
class Offer:
    base:int
    attempt:int
    end:float
    h:float
    low:t.Tensor
    high:t.Tensor
    error:float
    accept:bool

class Driver:
    def __init__(self,dev,rate=1.,tol=.125,limit=64):
        if rate<=0 or rate>8 or not (0<tol<=1):raise ValueError('outside toy domain')
        self.rate=rate
        self.tol=tol
        self.state=State(0.,t.tensor(1.,device=dev),1.)
        self.limit=limit
        self.attempt=0
        self.active=None
        self.evals=0
        self.accepted=[]
    def field(self,x):
        self.evals+=1
        return -self.rate*x
    def propose(self):
        if self.attempt>=self.limit:raise RuntimeError('step budget exhausted')
        s=self.state
        if self.active is not None or s.time>=1:raise ValueError('not ready')
        self.attempt+=1;self.active=self.attempt
        h=min(1.-s.time,s.h)
        a=self.field(s.value)
        low=s.value+h*a
        b=self.field(low)
        high=s.value+(.5*h)*(a+b)
        err=(high-low).abs().item()
        return Offer(s.version,self.attempt,s.time+h,h,low,high,err,err<=self.tol)
    def resolve(self,r):
        s=self.state
        if (r.base,r.attempt)!=(s.version,self.active):return 'obsolete'
        self.active=None
        if not r.accept:
            self.state=State(s.time,s.value,r.h*.5,s.version)
            return 'retry'
        self.state=State(r.end,r.high,r.h,s.version+1)
        self.accepted.append((s.version+1,r.end,r.high))
        return 'ok'
    def one(self):
        r=self.propose()
        return self.resolve(r)
    def run(self):
        while self.state.time<1:self.one()
        return self.state.value

def premature(dev,rate):
    d=Driver(dev,rate)
    q=d.propose()
    if q.accept:return None
    # Wrong order: advance time and overwrite the physical value before checking acceptance.
    d.state=State(q.end,q.high,q.h,d.state.version)
    assert d.resolve(q)=='retry'
    assert d.state.time==1 and not d.accepted
    return [d.state.value.item(),d.state.time,d.state.version]
def trace(dev,rate):
    d=Driver(dev,rate);seq=[];wrong=[];old=None
    while d.state.time<1:
        s=d.state
        q=d.propose()
        wrong.append([s.version+1,q.end,q.high.item()])
        if old is not None:assert d.resolve(old)=='obsolete'
        response=d.resolve(q)
        assert d.resolve(q)=='obsolete'
        v=d.state
        seq.append([q.attempt,s.version,s.time,s.value.item(),q.h,q.low.item(),q.high.item(),
                    q.error,response,v.version,v.time,v.value.item(),v.h,d.evals])
        old=q
    return dict(rate=rate,rows=seq,
                accepted=[[a,b,c.item()]for a,b,c in d.accepted],
                early=premature(dev,rate),
                every=wrong,attempts=d.attempt,evaluations=d.evals)
def check(dev):
    d=Driver(dev,8.,limit=3)
    try:d.run()
    except RuntimeError as e:
        assert str(e)=='step budget exhausted' and d.state.version==0
    else:raise AssertionError('must stop before progress')
    return {str(k):trace(dev,k)for k in (.25,1,4,8)}
