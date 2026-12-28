"""Transport-neutral messages shared with the later capstone. Only the key identifies a history."""
from typing import NamedTuple
from dataclasses import dataclass,asdict
import hashlib,json,math

def wire(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def digest(x):return hashlib.sha256(wire(x).encode()).hexdigest()
class Key(NamedTuple):
    rid:str
    member:int
    @property
    def name(self):return self.rid+str(self.member)
@dataclass(frozen=True)
class Request:
    rid:str
    model:str
    version:str
    initial:tuple
    members:tuple
    frames:int
    seed:int
    outputs:tuple=('field',)
    precision:str='fp32'
    derivative:str='none'
    deadline:int=9
    # Admission is separate from the old reference's immutable numerical description.
    arrival:int=0
    span:float=1.
    def keys(self):return tuple(Key(self.rid,i)for i in self.members)
    def origin(self,k):
        q=asdict(self)
        for name in ('arrival','span'):q.pop(name)
        return digest([q,k.member])
    def expected(self):
        return {(self.rid,k.member,j)for k in self.keys()for j in range(1,self.frames+1)}
class State(NamedTuple):
    version:int
    clock:float
    values:tuple
    history:str
    next_span:float
    attempt:int
    active:bool
    cancelled:bool
class Lease(NamedTuple):
    key:Key
    base:int
    generation:int
    slot:int
    allocation:int
class StepInput(NamedTuple):
    lease:Lease
    state:State
    random:tuple
    span:float
    plan:tuple
    input_hash:str
class StepResult(NamedTuple):
    values:tuple
    advance:float
    verdict:str
    next_span:float
    publish:tuple
    event:object
    reason:str
class Commit(NamedTuple):
    lease:Lease
    address:tuple
    input_hash:str
    result:StepResult
def prepare(lease,s,draw,plan):
    h=digest([lease.key,s.version,s.clock,s.values,s.history,draw,s.next_span,plan])
    return StepInput(lease,s,draw,s.next_span,plan,h)
def envelope(step,result):
    l=step.lease
    return Commit(l,(*l.key,l.base+1),step.input_hash,result)
class Stamp:
    """Explicit simulated completion. No device clock is inferred."""
    def __init__(self,token,role):
        self.lease=token;self.role=role
        self.recorded=False;self.completed=False
    def record(self):
        if self.recorded:raise RuntimeError('duplicate record')
        self.recorded=True
        return self
    def signal(self):
        if not self.recorded:raise RuntimeError('unrecorded')
        self.completed=True
        return self
    def ready(self):return self.recorded and self.completed
def immediate(l,role='produced'):return Stamp(l,role).record().signal()
class Log:
    def __init__(self,active=True):self.on=active;self.items=[]
    def emit(self,op,lease=None,**info):
        if not self.on:return
        event=dict(seq=len(self.items),op=op,**info)
        if lease is not None:
            event.update(key=lease.key.name,base=lease.base,turn=lease.generation,
                         slot=lease.slot,allocation=lease.allocation)
        self.items.append(event)
