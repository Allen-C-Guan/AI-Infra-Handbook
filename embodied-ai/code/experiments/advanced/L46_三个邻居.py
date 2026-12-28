"""NPU exact lexicographic selection for controlled integer grids, plus cancellation and adjoint cases."""
from pathlib import Path
import json,time,sys,math,random,statistics,struct
P=Path(__file__).resolve().parents[2]/'results/advanced/L46.json'
def rounding(x):return struct.unpack('f',struct.pack('f',x))[0]
def failure():
    x,y=8194,8195
    a,b,c=[rounding(v) for v in (x*x,y*y,2*x*y)]
    return [a,b,c,rounding(a+b),rounding(rounding(a+b)-c)]
def run():
    import torch,torch_npu
    torch.npu.set_device(0)
    torch.manual_seed(4146)
    rng=random.Random(3146)
    rows=[]
    for m,n in [(128,1024),(1024,8192)]:
        x=torch.randint(0,24,(m,3),dtype=torch.int32)
        y=torch.randint(0,24,(n,3),dtype=torch.int32)
        x[0]=0
        y[:5]=torch.tensor([[1,0,0],[0,1,0],[0,0,1],[1,0,0],[1,0,0]])
        keep=torch.arange(n)%13!=7
        keep[-1]=False
        y[-1]=0
        # Exact host int64, sorted by (d², global key index)
        sc=(x.long()[:,None]-y.long()[None]).square().sum(-1)*n+torch.arange(n)
        sc[:,~keep]=2**30
        ref=sc.topk(3,largest=False).values
        q=x.float().npu()
        k=y.float().npu()
        skip=(~keep).npu()
        ids=torch.arange(n,dtype=torch.float32,device='npu')
        def score(a,b,mm):
            v=k[a:b]
            if mm:
                d=q.square().sum(-1,keepdim=True)+v.square().sum(-1)[None]-2.*(q@v.t())
            else:
                d=(q[:,None,:]-v[None,:,:]).square().sum(-1)
            return (d*n+ids[a:b]).masked_fill(skip[None,a:b],float('inf'))
        def full(mm):return score(0,n,mm).topk(3,largest=False).values
        def chunk(width):
            best=None
            for start in range(0,n,width):
                item=score(start,start+width,True).topk(3,largest=False).values
                if best is None:best=item
                else:best=torch.cat((best,item),dim=1).topk(3,largest=False).values
            return best
        options=[('direct',lambda:full(False)),('mm',lambda:full(True)),('block',lambda:chunk(n//4)),('tile',lambda:chunk(n//16))]
        costs={}
        for name,op in options:
            for _ in range(3):op()
            torch.npu.synchronize()
            torch.npu.reset_peak_memory_stats()
            old=torch.npu.memory_allocated()
            val=op()
            torch.npu.synchronize()
            mem=torch.npu.max_memory_allocated()-old
            wrong=int((val.cpu().long()!=ref).sum().item())
            print(m,name,wrong,mem,flush=True)
            assert wrong==0
            del val
            costs[name]=dict(peak=mem,wrong=wrong,times=[])
        for i in range(7):
            rng.shuffle(options)
            for name,op in options:
                torch.npu.synchronize()
                t=time.perf_counter_ns()
                for _ in range(4):op()
                torch.npu.synchronize()
                costs[name]['times'].append((time.perf_counter_ns()-t)/4000)
        rows.append(dict(m=m,n=n,first=ref[0].tolist(),costs=costs))
    def back(dev):
        q=torch.tensor([[0.],[1.],[4.]],device=dev,requires_grad=True)
        k=torch.tensor([[2.],[7.]],device=dev,requires_grad=True)
        idx=torch.tensor([0,0,0],device=dev)
        loss=(q-k.index_select(0,idx)).square().sum()
        loss.backward()
        return [loss.item(),q.grad.flatten().tolist(),k.grad.flatten().tolist()]
    return dict(device=torch.npu.get_device_name(0),failure=failure(),cpu=back('cpu'),grad=back('npu'),cases=rows)
def uneven():
    trials=0
    rng=random.Random(463)
    for n in [0,1,2,7,53]:
        data=[(rng.randrange(4),i) for i in range(n) if i%5!=3]
        for k in [1,3,5]:
            for step in [1,2,4,11]:
                best=[]
                for a in range(0,len(data),step):
                    best=sorted(best+sorted(data[a:a+step])[:k])[:k]
                assert best==sorted(data)[:k]
                assert len(best)==min(k,len(data))
                trials+=1
    return trials
def check(d):
    assert uneven()==60
    print(d['failure'],d['grad'])
    assert d['failure']==failure() and d['failure'][-1]==-16.
    assert d['cpu']==d['grad']==[9.,[-4.,-2.,4.],[2.,0.]]
    for r in d['cases']:
        assert (3*23**2+1)*r['n']<2**24 and len(r['first'])==3
        print(r['m'],r['n'],r['first'])
        for name,row in r['costs'].items():
            assert not row['wrong'] and row['peak']>0 and len(row['times'])==7
            print(name,round(statistics.median(row['times']),2),round(row['peak']/2**20,2))
if __name__=='__main__':
    saved='--records' in sys.argv
    d=json.loads(P.read_text()) if saved else run()
    check(d)
    if not saved:P.write_text(json.dumps(d,indent=2)+'\n')
