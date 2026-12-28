"""One sample may exceed a budget before collate or device execution even starts."""
import inspect,random
from objective import *
from torch.utils.data import DistributedSampler
from torch_geometric.data import Data,Batch
from torch_geometric.loader import DynamicBatchSampler
from torch_geometric import __version__

def graph(k,edges):
    nodes=3+k
    u=t.arange(edges,dtype=t.long)%nodes
    return Data(x=t.arange(nodes).float().view(-1,1)+k*10,
                edge_index=t.stack([u,(u+1)%nodes]),sample_id=t.tensor([k]))
class Log:
    def __init__(self,counts):
        self.rows=[graph(k,v)for k,v in enumerate(counts)]
        self.history=[]
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        self.history.append(i);return self.rows[i]
def safe(counts,limit,drop=False):
    if limit<=0:raise ValueError
    bad=[i for i,c in enumerate(counts)if c>limit]
    if bad and not drop:raise ValueError(('oversize',bad))
    groups=[];hold=[];mass=0
    for i,c in enumerate(counts):
        if i in bad:continue
        if c<0:raise ValueError
        if hold and mass+c>limit:
            groups.append(hold);hold=[];mass=0
        hold.append(i);mass+=c
    if hold:groups.append(hold)
    assert sorted(sum(groups,[])+bad)==list(range(len(counts)))
    return dict(groups=groups,excluded=bad)
def trial(counts,skip):
    ds=Log(counts)
    s=DynamicBatchSampler(ds,max_num=10,mode='edge',shuffle=False,skip_too_big=skip)
    try:len(s)
    except ValueError as exc:length=str(exc)
    else:length='reported'
    batches=[list(ids)for ids in s]
    selection=ds.history.copy()
    out=[]
    for ids in batches:
        if not ids:
            out.append(None);continue
        bundle=Batch.from_data_list([ds[i]for i in ids])
        assert bundle.sample_id.tolist()==ids
        a,b=bundle.edge_index
        assert t.equal(bundle.batch[a],bundle.batch[b])
        out.append(dict(ids=ids,x=bundle.x.flatten().tolist(),ptr=bundle.ptr.tolist(),
                        batch=bundle.batch.tolist(),edge_index=[a.tolist(),b.tolist()],edges=bundle.num_edges))
    seen=sum(batches,[])
    return dict(counts=counts,selection=selection,collate=ds.history[len(selection):],
          skip=skip,batches=batches,visits=[seen.count(i)for i in range(len(counts))],
          lengths=length,packed=out)
def padding(seed):
    ans={}
    for drop in (False,True):
        samplers=[DistributedSampler(range(5),num_replicas=2,rank=i,shuffle=True,seed=seed,drop_last=drop)for i in range(2)]
        epochs=[]
        for epoch in (0,1):
            for s in samplers:s.set_epoch(epoch)
            rows=[list(s)for s in samplers]
            order=[i for pair in zip(*rows)for i in pair]
            base=t.randperm(5,generator=t.Generator().manual_seed(seed+epoch)).tolist()
            assert order==(base[:4]if drop else base+base[:1])
            epochs.append(dict(order=order,rows=rows,base=base,counts=[order.count(i)for i in range(5)]))
        ans['drop'if drop else 'repeat']=epochs
    return ans
def run(seed):
    shapes={'ordinary':[3,5,2,4,1,7],'front':[20,3,6,4,1,7],'end':[3,6,4,1,7,20],
        'zeros':[0,0,20,1],'all':[11,12,13]}
    cases={}
    for k,counts in shapes.items():
        try:answer=safe(counts,10)
        except ValueError as exc:answer=str(exc)
        cases[k]=dict(regular=trial(counts,False),skip=trial(counts,True),reject=answer,exclude=safe(counts,10,True))
    return dict(seed=seed,pyg=__version__,torch=t.__version__,
        source=sha(Path(inspect.getfile(DynamicBatchSampler)).read_bytes()),cases=cases,distributed=padding(seed))
if __name__=='__main__':save(sys.argv[2],run(int(sys.argv[1])))
