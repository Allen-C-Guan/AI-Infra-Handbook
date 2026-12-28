"""A small CPU ingest contract. The application retains labels and epochs outside the tensor kernel."""
from dataclasses import dataclass,replace
import torch

@dataclass(frozen=True)
class Reading:
    unit: str
    frame: str
    method: str
    interval: tuple  # minutes after the start of a common UTC day
    revision: int = 1

@dataclass(frozen=True)
class Sample:
    name:str
    source:tuple
    target:tuple
    x:torch.Tensor
    valid:torch.Tensor
    edge:torch.Tensor
    meta:Reading

@dataclass(frozen=True)
class Packed:
    keys:tuple
    sids:tuple
    tids:tuple
    meta:tuple
    sp:tuple
    tp:tuple
    ep:tuple
    x:torch.Tensor
    valid:torch.Tensor
    edge:torch.Tensor
    def split(self,j):
        a,b=self.sp[j:j+2];c,d=self.tp[j:j+2];u,v=self.ep[j:j+2]
        return Sample(self.keys[j],self.sids[a:b],self.tids[c:d],
            self.x[a:b].clone(),self.valid[a:b].clone(),
            self.edge[:,u:v]-torch.tensor([[a],[c]]),self.meta[j])
    def tensors(self):
        return self.x,self.valid,self.edge,self.x.new_zeros(len(self.tids))

def samples():
    known=Reading('m/s','ENU','point',(720,720))
    return (
        Sample('A',(11,13,17,19),(101,103,109),
               torch.tensor([0.,2.,0.,6.]),torch.tensor([True,True,False,True]),
               torch.tensor([[3,0,1,2,0],[1,0,0,1,1]]),known),
        Sample('B',(31,37,41),(201,203,205,207),
               torch.tensor([8.,0.,2.]),torch.tensor([True,False,True]),
               torch.tensor([[2,1,0,0],[2,1,0,2]]),known),
    )

def check(t):
    def need(ok,reason):
        if not ok:raise ValueError(reason)
    n,m=len(t.source),len(t.target)
    need(n>0 and m>0 and len(set(t.source))==n and len(set(t.target))==m,'identity')
    need(isinstance(t.meta,Reading),'metadata')
    need(t.meta.unit=='m/s','unit')
    need(t.meta.frame=='ENU','frame')
    need(t.meta.method=='point' and t.meta.interval==(720,720),'time')
    need(all(q.device.type=='cpu' for q in (t.x,t.valid,t.edge)),'host input only')
    need(t.x.shape==(n,) and t.x.dtype==torch.float32,'values')
    need(t.valid.shape==(n,) and t.valid.dtype==torch.bool,'validity')
    need(torch.isfinite(t.x[t.valid]).all().item(),'nonfinite')
    e=t.edge
    need(e.dtype==torch.long and e.ndim==2 and len(e)==2,'edge format')
    if e.numel():
        need(e.min().item()>=0 and e[0].max().item()<n and e[1].max().item()<m,'bounds')

def pack(items):
    if not items or len(set(s.name for s in items))!=len(items):raise ValueError('batch keys')
    sp=[0];tp=[0];ep=[0];indices=[]
    for s in items:
        check(s)
        off=torch.tensor([[sp[-1]],[tp[-1]]])
        indices.append(s.edge+off)
        sp.append(sp[-1]+len(s.source));tp.append(tp[-1]+len(s.target));ep.append(ep[-1]+s.edge.shape[1])
    return Packed(tuple(s.name for s in items),sum((s.source for s in items),()),
                  sum((s.target for s in items),()),tuple(s.meta for s in items),
                  tuple(sp),tuple(tp),tuple(ep),torch.cat([s.x for s in items]),
                  torch.cat([s.valid for s in items]),torch.cat(indices,1))

def reduce_values(x,ok,edge,zeros):
    # zeros specifies the complete output domain, including isolated trailing targets.
    src,dst=edge.unbind(0)
    good=ok[src]
    value=torch.where(good,x[src],0.)
    total=zeros.index_add(0,dst,value)
    count=zeros.index_add(0,dst,good.to(zeros.dtype))
    return total/count.clamp_min(1),count>0

def run(b):return reduce_values(*b.tensors())

def deliver(b,y,valid):
    if y.shape!=valid.shape or y.shape!=(len(b.tids),):raise ValueError('shape')
    return {b.keys[j]:{str(b.tids[k]):(float(y[k]) if valid[k] else None)
                       for k in range(b.tp[j],b.tp[j+1])}for j in range(len(b.keys))}

def reference(s):
    # Serial keyed reducer, independent of local offsets and tensor scatter.
    check(s)
    tmp={str(k):[]for k in s.target}
    for left,right in s.edge.t().tolist():
        if s.valid[left]:tmp[str(s.target[right])].append(float(s.x[left]))
    return {k:sum(v)/len(v) if v else None for k,v in tmp.items()}

def reorder(s,src_order,tgt_order):
    u=torch.tensor(src_order);v=torch.tensor(tgt_order)
    if sorted(src_order)!=list(range(len(s.source))) or sorted(tgt_order)!=list(range(len(s.target))):
        raise ValueError('permutation')
    edge=torch.stack([u.argsort()[s.edge[0]],v.argsort()[s.edge[1]]])
    return replace(s,source=tuple(s.source[k]for k in src_order),target=tuple(s.target[k]for k in tgt_order),
                   x=s.x[u],valid=s.valid[u],edge=edge)
