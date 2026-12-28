"""Check packed, padded and receiver-sorted representations against a keyed reference."""
import json,sys
from pathlib import Path
from dataclasses import replace
import torch
from torch_geometric.data import Data,Batch,HeteroData
import torch_geometric
from batch import *

def same(s,t):
    return all(getattr(s,k)==getattr(t,k)for k in ('name','source','target','meta')) and all(
         torch.equal(getattr(s,k),getattr(t,k))for k in ('x','valid','edge'))

def payload(*ts):
    return sum(q.untyped_storage().nbytes()for q in ts)

class Bridge(Data):
    def __inc__(self,key,value,*args,**kwargs):
        if key=='edge_index':return torch.tensor([[self.station.size(0)],[self.cell.size(0)]])
        return super().__inc__(key,value,*args,**kwargs)
    def __cat_dim__(self,key,value,*args,**kwargs):
        if key=='edge_index':return 1
        return super().__cat_dim__(key,value,*args,**kwargs)

def verify_pyg(items,b):
    # For this flat container the top-level batch/ptr refer only to source stations.
    data=[Bridge(num_nodes=len(s.source),station=s.x,site_id=torch.tensor(s.source),cell=torch.tensor(s.target),
                 valid=s.valid,edge_index=s.edge) for s in items]
    py=Batch.from_data_list(data,follow_batch=['station','cell'])
    assert torch.equal(py.edge_index,b.edge) and torch.equal(py.station,b.x)
    assert list(b.sp)==py.station_ptr.tolist() and list(b.tp)==py.cell_ptr.tolist()
    assert torch.equal(py.ptr,py.station_ptr)
    many=[]
    for s in items:
        h=HeteroData()
        h['station'].x=s.x[:,None]
        h['station'].valid=s.valid
        h['cell'].num_nodes=len(s.target)
        h['cell'].ident=torch.tensor(s.target)
        h['station','reads','cell'].edge_index=s.edge
        many.append(h)
    joined=Batch.from_data_list(many)
    assert torch.equal(joined['station'].ptr,py.station_ptr)
    assert torch.equal(joined['cell'].ptr,py.cell_ptr)
    assert torch.equal(joined['station','reads','cell'].edge_index,py.edge_index)
    for item,sample in zip(joined.to_data_list(),items):
        assert item['cell'].num_nodes==len(sample.target)
        assert torch.equal(item['station','reads','cell'].edge_index,sample.edge)
    for a,v in zip(py.to_data_list(),data):
        for key in ('station','cell','edge_index','site_id','valid'):
            assert torch.equal(a[key],v[key])
    out=reduce_values(py.station,py.valid,py.edge_index,py.station.new_zeros(len(py.cell)))
    assert deliver(b,*out)=={s.name:reference(s)for s in items}
    return dict(hetero_match=True,**{k:getattr(py,k).tolist()for k in ['station_ptr','cell_ptr','station_batch','cell_batch','edge_index']})

def representations(b):
    x,ok,ij,z=b.tensors()
    src,dst=ij
    n=len(z)
    count=torch.bincount(dst,minlength=n)
    order=dst.argsort(stable=True)
    inv=order.argsort()
    ptr=torch.cat((torch.zeros(1,dtype=torch.long),count.cumsum(0)))
    col=src.index_select(0,order)
    assert torch.equal(col[inv],src)
    assert torch.equal(torch.repeat_interleave(torch.arange(n),count)[inv],dst)
    # Each slot stores one source row, including a legitimate zero. Do not read sentinel -1.
    pad=torch.full((n,int(count.max().item())), -1,dtype=torch.long)
    for j,(lo,hi)in enumerate(zip(ptr[:-1],ptr[1:])):pad[j,:hi-lo]=col[lo:hi]
    member=pad>=0
    address=pad.clamp_min(0)
    readok=member&ok[address]
    sums=torch.where(readok,x[address],0.).sum(1)
    hits=readok.sum(1)
    expect=run(b)
    assert torch.equal(expect[0],sums/hits.clamp_min(1))and torch.equal(expect[1],hits>0)
    # Receiver-sorted row representation. Skip invalid measurements; count every valid edge.
    g=ok[col]
    def segment(v):return torch.segment_reduce(v,'sum',lengths=ptr.diff())
    total=segment(torch.where(g,x[col],0.))
    cnt=segment(g.float())
    assert torch.equal(total/cnt.clamp_min(1),expect[0]) and torch.equal(cnt,hits.float())
    return dict(degree=count.tolist(),order=order.tolist(),inverse=inv.tolist(),ptr=ptr.tolist(),
        col=col.tolist(),padded=pad.tolist(),membership=member.int().tolist(),valid_edges=readok.int().tolist(),
        hits=hits.tolist(),bytes=dict(coo=payload(ij),padded=payload(pad,member),
        rows=payload(ptr,col),undo=payload(inv)),wrong_denominator=(sums/count.clamp_min(1)).tolist(),
        mistaken_zero=torch.where((x[address]!=0)&readok,x[address],0.).sum(1).div(
            ((x[address]!=0)&readok).sum(1).clamp_min(1)).tolist())

def main(out):
    torch.set_num_threads(1)
    a,c=samples()
    gold={s.name:reference(s)for s in (a,c)}
    logs=[]
    for items in ((a,c),(c,a),(reorder(a,[2,0,3,1],[2,0,1]),reorder(c,[1,2,0],[2,0,3,1]))):
        b=pack(items)
        assert all(same(s,b.split(j))for j,s in enumerate(items))
        assert deliver(b,*run(b))==gold
        logs.append(dict(keys=b.keys,src_id=b.sids,dst_id=b.tids,ep=b.ep,pyg=verify_pyg(items,b)))
    b=pack((a,c))
    bad=b.edge.clone();bad[1,b.ep[1]:]+=1
    assert bad[1].max()<7
    wrong=deliver(b,*reduce_values(b.x,b.valid,bad,torch.zeros(len(b.tids))))
    assert wrong!=gold
    # A permutation is applied to IDs and readings but the old edges are left in place.
    r=reorder(a,[2,0,3,1],[2,0,1])
    badlabels=reference(replace(r,edge=a.edge))
    assert badlabels!=gold['A']
    # An arrival with zero edges must still have every target.
    empty=replace(c,edge=c.edge[:,:0])
    eb=pack((empty,))
    assert all(v is None for v in deliver(eb,*run(eb))['B'].values())
    badcases=[]
    for s in [replace(a,meta=replace(a.meta,unit='?')),replace(a,meta=replace(a.meta,frame='NED')),
              replace(a,meta=replace(a.meta,method='mean',interval=(660,720))),replace(a,edge=a.edge-1),
              replace(c,edge=c.edge+2),replace(a,target=(101,103,103)),
              replace(a,x=torch.tensor([0.,float('nan'),0.,6.]))]:
        try:pack((s,))
        except ValueError as err:badcases.append(str(err))
        else:raise AssertionError('invalid frame accepted')
    assert len(badcases)==7
    # NaN at a masked position must not contaminate the result.
    hole=replace(a,x=torch.tensor([0.,2.,float('nan'),6.]))
    q=pack((hole,));assert deliver(q,*run(q))['A']==gold['A']
    assert not torch.isfinite(hole.x*hole.valid).all()
    info=dict(torch=torch.__version__,pyg=torch_geometric.__version__,packed=logs,correct=gold,
              wrong_offset=wrong,wrong_identity=badlabels,rejected=badcases,
              representation=representations(b))
    with out.open('x')as f:json.dump(info,f,indent=1)
    print(gold,wrong,info['representation']['bytes'])
if __name__=='__main__':main(Path(sys.argv[1]))
