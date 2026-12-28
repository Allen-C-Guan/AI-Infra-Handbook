"""Same group of sixteen BF16 weights, touching a subset or the full set in each run."""
from pathlib import Path
import statistics,sys,json,time,random,math
P=Path(__file__).resolve().parents[2]/'results/advanced/L36-cycle.json'
def run():
    import torch,torch_npu
    torch.npu.set_device(0)
    torch.manual_seed(3107)
    rng=random.Random(3107)
    cases=[]
    for m,k,n in [(1,4096,11008),(56,4096,11008),(440,4096,11008),(440,11008,4096)]:
        x=torch.randn(m,k,device='npu',dtype=torch.bfloat16)
        y=torch.empty((m,n),device='npu',dtype=x.dtype)
        w=[torch.randn(n,k,device='npu',dtype=x.dtype).t() for _ in range(16)]
        def launch(batch):
            for b in batch:torch.mm(x,b,out=y)
        launch(w*2)
        torch.npu.synchronize()
        a,b=[torch.npu.Event(enable_timing=True) for _ in range(2)]
        for i in range(10):
            order=[1,16]
            rng.shuffle(order)
            for reps in order:
                seq=w[:reps]*(32//reps)
                a.record()
                launch(seq)
                b.record()
                torch.npu.synchronize()
                t=a.elapsed_time(b)*1000/len(seq)
                ref=x[:2].cpu().double()@seq[-1][:,:6].cpu().double()
                err=(y[:2,:6].cpu().double()-ref).abs()
                assert torch.all(err<0.02+0.006*ref.abs())
                cases.append(dict(m=m,n=n,k=k,trial=i,distinct=reps,us=t,err=err.max().item()))
    return dict(device=torch.npu.get_device_name(0),cases=cases)
def verify(data):
    d=data['cases']
    assert len(d)==80
    for m,k in sorted(set((r['m'],r['k']) for r in d)):
        for nr in [1,16]:
            series=[r['us'] for r in d if r['m']==m and r['k']==k and r['distinct']==nr]
            assert len(series)==10 and all(v>0 for v in series)
            print(m,k,nr,*[round(v,3) for v in (min(series),statistics.median(series),max(series))])
if __name__=='__main__':
    check='--records' in sys.argv
    d=json.loads(P.read_text()) if check else run()
    verify(d)
    if not check:P.write_text(json.dumps(d,indent=2)+'\n')
