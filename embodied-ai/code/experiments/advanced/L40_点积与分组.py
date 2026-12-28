"""200 queries per room. Validity defined by membership in consecutive groups of k."""
from pathlib import Path
import sys,json,statistics,random
from time import perf_counter_ns
P=Path(__file__).resolve().parents[2]/'results/advanced/L40.json'
def build(b,n,k,d,torch):
    from torch.nn.functional import pad
    g=n//k
    cpuq,cpuh=[torch.randint(-1,2,(b,n,d),dtype=torch.int32) for i in range(2)]
    qt=cpuq.reshape(b*g,k,d)
    ht=cpuh.reshape(b*g,k,d)
    target=(qt.float()@ht.float().transpose(1,2)).reshape(b,n,k)
    x,h=[t.to(device='npu',dtype=torch.bfloat16) for t in [cpuq,cpuh]]
    j=torch.arange(n).view(-1,1)//k*k+torch.arange(k)
    room_index=(torch.arange(n)[:,None]*n+j).flatten().npu()
    global_index=((torch.arange(b*n).view(b,n,1)*b*n+j+torch.arange(b)[:,None,None]*n).flatten()).npu() if b<=8 else None
    def vector():
        if k==1:return (x*h).sum(-1,keepdim=True)
        a=x.reshape(b*g,k,1,d)
        c=h.reshape(b*g,1,k,d)
        return (a*c).sum(-1).reshape(b,n,k)
    def grouped():
        return torch.bmm(x.view(b*g,k,d),h.view(b*g,k,d).transpose(1,2)).view(b,n,k)
    def byroom():
        prod=torch.bmm(x,h.transpose(1,2))
        return prod.flatten(1).index_select(1,room_index).reshape(b,n,k)
    def full():
        prod=torch.mm(x.view(-1,d),h.view(-1,d).t())
        return prod.flatten().index_select(0,global_index).view(b,n,k)
    a=(k+15)//16*16
    def padded():
        q,s=[pad(t.view(b*g,k,d),(0,0,0,a-k)) for t in (x,h)]
        return torch.bmm(q,s.transpose(1,2))[:,:k,:k].contiguous().view(b,n,k)
    funcs={'vec':vector,'group':grouped,'room':byroom}
    if b<=8:funcs['full']=full
    if k!=a:funcs['pad']=padded
    return target,funcs
def run():
    import torch,torch_npu
    torch.npu.set_device(0)
    torch.manual_seed(3140)
    rng=random.Random(3140)
    rows=[]
    for b,n,k,d in [(b,200,k,64) for b in (1,8,64) for k in (1,8,25,100)]+[(8,200,1,3),(8,200,8,3)]+[(8,8*k,k,64) for k in (15,16,17,31,32,33)]:
        ref,fn=build(b,n,k,d,torch)
        keys=list(fn)
        for key,f in fn.items():
            assert torch.equal(f().cpu().float(),ref),key
            for _ in range(4):f()
            torch.npu.synchronize()
        for trial in range(9):
            rng.shuffle(keys)
            for key in keys:
                f=fn[key]
                inner=8 if b*k>1000 else 24
                torch.npu.synchronize()
                start=perf_counter_ns()
                for _ in range(inner):result=f()
                torch.npu.synchronize()
                ns=perf_counter_ns()-start
                assert torch.equal(result.cpu().float(),ref)
                rows.append(dict(b=b,n=n,k=k,d=d,trial=trial,mode=key,ns=ns,inner=inner,match=True))
    return dict(device=torch.npu.get_device_name(0),rows=rows)
def check(d):
    seen={}
    for r in d['rows']:
        a=tuple(r[k] for k in ('b','n','k','d'))
        b,n,k,width=a
        assert n%k==0 and r['ns']>0 and r['match']
        valid=b*n*k
        total={'vec':valid,'group':valid,'pad':b*n//k*((k+15)//16*16)**2,'room':b*n*n,'full':(b*n)**2}
        assert total[r['mode']]>=valid
        seen.setdefault(a,{}).setdefault(r['mode'],[]).append(r['ns']/r['inner']/1000)
    assert len(seen)==20
    for a,items in seen.items():
        assert all(len(ts)==9 for ts in items.values())
        print(*a,*(round(statistics.median(items[key]),2) if key in items else '-' for key in ['vec','group','pad','room','full']))
if __name__=='__main__':
    saved='--records' in sys.argv
    d=json.loads(P.read_text()) if saved else run()
    check(d)
    if not saved:P.write_text(json.dumps(d,indent=2)+'\n')
