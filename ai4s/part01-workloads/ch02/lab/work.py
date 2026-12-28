"""The explicit tensor contract. Only the selected forward program is charged."""
from dataclasses import dataclass
import math
import torch
from torch_geometric.data import Batch,Data

WIDTH=16
CAP=128*1024

@dataclass
class Job:
    name:str
    data:Data
    steps:int=1

def graph(n,kind):
    if kind=='empty':
        return torch.empty((2,0),dtype=torch.long)
    if kind in ('chain','star'):
        b=torch.arange(1,n)
        a=b-1 if kind=='chain' else torch.zeros_like(b)
        return torch.stack((torch.cat((a,b)),torch.cat((b,a))))
    k=int(kind)
    assert k>1 and n%k==0
    i=torch.arange(n)
    u=i.repeat_interleave(k-1)
    jump=torch.arange(1,k).repeat(n)
    v=u//k*k+(u+jump)%k
    return torch.stack([u,v])

def job(name,n,kind,steps=1):
    v=torch.arange(n*WIDTH).reshape(n,WIDTH)
    x=((v*13+ord(name))%31-15).float()/8
    return Job(name,Data(x=x,edge_index=graph(n,kind)),steps)

def stream():
    return [job(*args)for args in [
        ('A',64,'chain'),('B',64,'star'),('C',64,8),('D',64,'chain'),
        ('E',64,4),('F',64,'star'),('G',4,'chain',18),('H',64,'chain'),
        ('I',64,8),('J',64,16),('K',1024,'empty'),('L',64,'chain')]]

def amount(n,e):
    return 2*n*WIDTH*4+e*(2*8+3*WIDTH*4)

def meta(data,with_rows=True):
    x,ij=data.x,data.edge_index
    if x.device.type!='cpu' or ij.device.type!='cpu':
        raise ValueError('collect metadata on the producer, before device copy')
    if x.ndim!=2 or x.shape[1]!=WIDTH or x.dtype!=torch.float32 or x.shape[0]==0:
        raise ValueError('requires positive N, FP32, D=16')
    if ij.ndim!=2 or ij.shape[0]!=2 or ij.dtype!=torch.int64:
        raise ValueError('expected dense int64 [2,E]')
    if any(not a.is_contiguous() or a.untyped_storage().nbytes()!=a.numel()*a.element_size()
           for a in (x,ij)):
        raise ValueError('expected compact buffers')
    n,e=len(x),ij.shape[1]
    if e and (ij.min().item()<0 or ij.max().item()>=n):raise ValueError('bad endpoint')
    row=dict(n=n,e=e,width=WIDTH,dtype='float32',index='int64',bytes=amount(n,e))
    if with_rows:
        counts=torch.bincount(ij[1],minlength=n)
        row.update(hot=counts.max().item(),lanes=[int(counts[j::4].sum())for j in range(4)])
    return row

def work(x,ij,observe=False):
    out=torch.zeros_like(x)
    src,dst=ij.unbind(0)
    left=x.index_select(0,src)
    right=x.index_select(0,dst)
    msg=left-right
    out.index_add_(0,dst,msg)
    detail=None
    if observe:
        slots={'x':x,'out':out,'edge_index':ij,'left':left,'right':right,'message':msg}
        detail={k:t.untyped_storage().nbytes() for k,t in slots.items()}
        live=[t.untyped_storage().data_ptr()for t in slots.values() if t.numel()]
        assert len(live)==len(set(live))
        assert src.untyped_storage().nbytes()==detail['edge_index']
        assert sum(detail.values())==amount(x.size(0),ij.size(1))
    return out,detail

def reference(j):
    # Independent, serial accumulation. Does not use the batcher or index_add_.
    x=j.data.x
    edges=j.data.edge_index.t().tolist()
    for _ in range(j.steps):
        out=torch.zeros_like(x)
        for a,b in edges:out[b]+=x[a]-x[b]
        x=out
    return x

def merged(parts):
    batch=Batch.from_data_list(parts)
    loc=batch.ptr.tolist()
    # Validate each original graph, including graphs with no edges.
    cursor=0
    for start,end,part in zip(loc,loc[1:],parts):
        if end-start!=part.num_nodes:raise RuntimeError('wrong node boundary')
        stop=cursor+part.num_edges
        if not torch.equal(batch.edge_index[:,cursor:stop],part.edge_index+start):
            raise RuntimeError('wrong endpoint ownership')
        cursor=stop
    assert cursor==batch.num_edges
    return batch,loc

def run_batch(group,refs):
    """Run a cooperative batch to completion. Repack only at the next step boundary."""
    live=[(j,j.data)for j in group]
    waves=[]
    with torch.inference_mode():
        for step in range(1,max(j.steps for j in group)+1):
            batch,loc=merged([p for j,p in live])
            n,e=batch.num_nodes,batch.num_edges
            # Diagnostic CPU verification, no cap violations are executed.
            if amount(n,e)>CAP:raise RuntimeError('over capacity')
            result,slots=work(batch.x,batch.edge_index,True)
            waves.append(dict(step=step,ids=''.join(j.name for j,_ in live),n=n,e=e,
                              slots=slots,total=sum(slots.values()),
                              ticks=3+math.ceil(n/128)+math.ceil(e/256)))
            next_live=[]
            for a,b,(j,p) in zip(loc,loc[1:],live):
                q=result[a:b]
                if step==j.steps:
                    torch.testing.assert_close(q,refs[j.name],atol=0,rtol=0)
                else:
                    next_live.append((j,Data(x=q.clone(),edge_index=p.edge_index)))
            live=next_live
    assert not live
    return waves
