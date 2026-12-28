"""The lifetime of a plan descriptor and that of a mutable row are different."""
from protocol import *
from dataclasses import dataclass
class Memory:
    def __init__(self,log,capacity=3):
        self.log=log;self.now={};self.count=[0]*capacity;self.peak=0
    def claim(self,k,v,n,i):
        if i in self.now or not 0<=i<len(self.count):raise RuntimeError('no free row')
        self.count[i]+=1
        l=Lease(k,v,n,i,self.count[i])
        self.now[i]=l
        self.peak=max(self.peak,len(self.now))
        return l
    def owns(self,l):return self.now.get(l.slot)==l
    def give(self,l,event):
        if not self.owns(l)or event.lease!=l or event.role!='last-read'or not event.ready():
            self.log.emit('hold',l,role=event.role)
            return False
        del self.now[l.slot]
        self.log.emit('free',l)
        return True

@dataclass(frozen=True)
class Plan:
    signature:tuple
    rows:int
    backend:str
    width:int

class Plans:
    """Bounded directory of immutable descriptors. Mutable executables belong to a single lane."""
    def __init__(self,log,limit=2):
        self.log=log;self.limit=limit;self.live={};self.uses={};self.next=0
    def take(self,p,leases):
        if not leases:raise ValueError("empty batch")
        if p not in self.live:
            if len(self.live)==self.limit:
                victim=next((k for k in self.live if not self.live[k]),None)
                if victim is None:
                    self.log.emit('full',signature=p.signature)
                    return None
                del self.live[victim]
                self.log.emit('evict',signature=victim.signature)
            self.live[p]=set()
            self.log.emit('build',signature=p.signature,rows=p.rows,backend=p.backend)
        self.next+=1
        self.live[p].add(self.next)
        self.uses[self.next]=(p,tuple(leases))
        return self.next
    def put(self,token,leases,last_reads):
        if token not in self.uses or tuple(leases)!=self.uses[token][1] or not leases or len(leases)!=len(last_reads):return False
        if any(e.lease!=l or e.role!='last-read'or not e.ready()for l,e in zip(leases,last_reads)):return False
        self.live[self.uses.pop(token)[0]].remove(token)
        return True
