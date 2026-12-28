"""Proposal -> guard -> measured tensor ledger -> explicit simulated queue clock."""
from pathlib import Path
import json,sys,platform,collections
import torch, torch_geometric
from torch_geometric.data import Data,Batch
from torch_geometric.loader import DynamicBatchSampler
from work import Job,WIDTH,CAP,job,stream,amount,meta,merged,work,run_batch,reference

def split_bytes(order,amounts,cap):
    batch=[];cost=0
    for i in order:
        v=amounts[i]
        if batch and cost+v>cap:
            yield batch
            batch=[];cost=0
        if v>cap:
            yield [i]  # keep the failure visible to the common guard
            continue
        batch.append(i)
        cost+=v
    if batch:yield batch

def propose(jobs,rows):
    order=list(range(len(jobs)))
    data=[j.data for j in jobs]
    weights=[r['bytes']for r in rows]
    d={'two':[order[i:i+2]for i in range(0,len(order),2)]}
    for key,mode,limit in [('nodes','node',128),('edges','edge',512)]:
        sampler=DynamicBatchSampler(data,max_num=limit,mode=mode,shuffle=False,skip_too_big=False)
        d[key]=[a for a in sampler]
    d['bytes']=list(split_bytes(order,weights,CAP))
    # The next two exercises may reorder all jobs already waiting at tick zero.
    d['short']=list(split_bytes(sorted(order,key=lambda i:jobs[i].steps),weights,CAP))
    by_name={j.name:i for i,j in enumerate(jobs)}
    h=by_name['H']
    moved=[i for i in order if i!=h]
    moved.insert(moved.index(by_name['D']),h)
    d['moveH']=list(split_bytes(moved,weights,CAP))
    return d

def verify(proposals,cost,cap):
    accepted=[];rejected=[];repairs=[]
    for ids in proposals:
        total=sum(cost[i] for i in ids)
        if total<=cap:
            accepted.append(ids)
        else:
            if len(ids)>1:repairs.append(ids)
            for i in ids:
                if cost[i]>cap:rejected.append(i)
                else:accepted.append([i])
    return accepted,rejected,repairs

def assess(jobs,rows,proposals,refs):
    label=lambda block:''.join(jobs[i].name for i in block)
    cost=[q['bytes'] for q in rows]
    flat=lambda segments:[i for group in segments for i in group]
    assert sorted(flat(proposals))==list(range(len(jobs)))
    batches,rejected,repairs=verify(proposals,cost,CAP)
    assert sorted(flat(batches)+rejected)==list(range(len(jobs)))
    assert all(cost[i]>CAP for i in rejected)
    ledger=[];start={};finish={};clock=0
    for b in batches:
        ids=label(b)
        for rid in ids:start[rid]=clock
        waves=run_batch([jobs[i]for i in b],refs)
        assert sum(cost[i]for i in b)==waves[0]['total']
        for w in waves:
            w['start']=clock
            clock+=w['ticks']
            for rid in w['ids']:finish[rid]=clock
        ledger.append(dict(block=ids,waves=waves))
    all_wait=sorted(start.values())
    return dict(proposals=list(map(label,proposals)),proposed_bytes=[sum(cost[i] for i in ids)for ids in proposals],
        proposal_peak=max(sum(cost[i]for i in ids)for ids in proposals),repairs=list(map(label,repairs)),
        rejected=label(rejected),accepted=list(map(label,batches)),
        tensor_peak=max(w['total']for u in ledger for w in u['waves']),
        wave_count=sum(len(a['waves'])for a in ledger),start=start,finish=finish,
        max_start=max(all_wait),median_start=all_wait[len(all_wait)//2],last=clock,ledger=ledger)

def offsets():
    # Stable external IDs should not be renumbered.
    class Scaled(Data):
        def __inc__(self,key,value,*a,**kw):
            if key=='station_index':return 0
            return super().__inc__(key,value,*a,**kw)
    def blocks(cls):
        a=cls(x=torch.tensor([[1.],[3.],[9.]]),edge_index=torch.tensor([[0,1],[1,0]]),
              station_index=torch.tensor([40,50,70]))
        b=cls(x=torch.tensor([[5.],[2.]]),edge_index=torch.tensor([[0,1],[1,0]]),
              station_index=torch.tensor([41,99]))
        return a,b
    a,b=blocks(Data)
    right,loc=merged([a,b])
    wrong=torch.cat([a.edge_index,b.edge_index],1)
    def agg(edges):return work(right.x,edges)[0].flatten().tolist()
    no_bumps=Batch.from_data_list(list(blocks(Scaled)))
    output=dict(ptr=loc,batch=right.batch.tolist(),edge_index=right.edge_index.tolist(),
                correct=agg(right.edge_index),incorrect=agg(wrong),
                raw_station=right.station_index.tolist(),recovered=right.to_data_list()[1].station_index.tolist(),
                stable_station=no_bumps.station_index.tolist())
    assert output['correct']==[2.,-2.,0.,-3.,3.] and output['incorrect']==[4.,-4.,0.,0.,0.]
    assert output['raw_station']!=output['stable_station'] and output['recovered']==[41,99]
    return output

def stress():
    small=[job(k,4,kind)for k,kind in zip('abc',['chain','star',4])]
    rows=[dict(**meta(j.data),degree=torch.bincount(j.data.edge_index[1],minlength=4).tolist()) for j in small]
    dup=job('Z',4,'chain')
    before=meta(dup.data)
    dup.data.edge_index[0,1]=4
    try:meta(dup.data)
    except ValueError as e:bad=str(e)
    else:raise AssertionError
    d=job('R',64,'chain').data
    backing=torch.empty((65,WIDTH));backing[:64].copy_(d.x);d.x=backing[:64]
    try:meta(d)
    except ValueError as e:view=str(e)
    else:raise AssertionError
    # Same graph counts and max degree, but hottest lane changes if rows move.
    # Destination-only row permutations, not claimed to be a full graph relabel.
    dst1=torch.tensor([0,0,0,0,4,4,4,4])
    dst2=torch.tensor([0,0,0,0,1,1,1,1])
    lanes=[meta(Data(x=torch.ones(8,WIDTH),edge_index=torch.stack((torch.arange(8),v)))) for v in (dst1,dst2)]
    assert [max(d['lanes']) for d in lanes]==[8,4]
    cases=[job('X',64,16).data,job('Y',64,'chain').data]
    skips={}
    for skip in (False,True):
        s=DynamicBatchSampler(cases,max_num=512,mode='edge',skip_too_big=skip,shuffle=False)
        skips[str(skip)]=[list(batch) for batch in s]
    return dict(rows=rows,bad=bad,view=view,lanes=lanes,oversize=skips)

def main(folder):
    torch.set_num_threads(1)
    folder.mkdir(parents=True,exist_ok=False)
    jobs=stream()
    rows=[dict(id=j.name,steps=j.steps,**meta(j.data))for j in jobs]
    refs={j.name:reference(j)for j in jobs}
    policies={k:assess(jobs,rows,p,refs)for k,p in propose(jobs,rows).items()}
    assert all(v['rejected']=='J' for v in policies.values())
    assert policies['bytes']['repairs']==[]
    assert policies['moveH']['finish']['H']<=30 and policies['moveH']['finish']['G']<=110
    assert policies['short']['finish']['H']<policies['bytes']['finish']['H']
    # One unit below the exact fit rejects the isolated graph K.
    assert amount(1024,0)==CAP and verify([[0]],[CAP],CAP-1)[1]==[0]
    info=dict(torch=torch.__version__,pyg=torch_geometric.__version__,python=platform.python_version(),
              arch=platform.machine(),device='cpu',threads=1,cap=CAP,rows=rows,
              offsets=offsets(),stress=stress(),policies=policies)
    (folder/'queue.json').write_text(json.dumps(info,indent=2)+'\n')
    for key,v in policies.items():print(key,v['accepted'],v['max_start'],v['last'])
if __name__=='__main__':main(Path(sys.argv[1]))
