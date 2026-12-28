"""Same projected Jacobi update on host or device, including conversion of a strided host batch."""
from pathlib import Path
import json,time,statistics,random,sys,math
P=Path(__file__).resolve().parents[2]/'results/advanced/L56.json'
def run():
    import torch,torch_npu
    import torch.nn.functional as F
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    torch.manual_seed(4156)
    rng=random.Random(3156)
    dev='npu:0'
    rows=[]
    C=32
    W=torch.zeros(C,C)
    i=torch.arange(C-1)
    W[i,i+1]=1.
    W[i+1,i]=1.
    wd=W.to(dev)
    def solve(rhs,w,sweeps,stencil=False):
        x=torch.zeros_like(rhs)
        for k in range(sweeps):
            if stencil:
                t=F.pad(x,(1,1))
                adj=t[:,:-2]+t[:,2:]
            else:adj=x@w
            x=torch.relu((rhs+adj)*(1./3.))
        return x
    def timing(fn,inside):
        st=time.perf_counter_ns()
        for _ in range(inside):out=fn()
        return (time.perf_counter_ns()-st)/1.e3/inside,out
    def barrier(fn):
        y=fn()
        torch.npu.synchronize()
        return y
    with torch.inference_mode():
        for b in [8,128,2048,32768]:
            raw=torch.randn(C,b)
            x=raw.t().contiguous()
            dx=x.to(dev)
            for it in [1,16]:
                cpu=lambda:solve(x,W,it)
                gpu=lambda:solve(dx,wd,it)
                methods=dict(pack=lambda:raw.t().contiguous(),
                    cpu_packed=cpu,cpu=lambda:solve(raw.t().contiguous(),W,it),
                    stencil=lambda:solve(raw.t().contiguous(),W,it,True),
                    h2d=lambda:barrier(lambda:x.to(dev)),resident=lambda:barrier(gpu),
                    d2h=lambda:dx.cpu(),total=lambda:solve(raw.t().contiguous().to(dev),wd,it).cpu())
                truth=solve(x.double(),W.double(),it,True)
                baseline=cpu()
                ww={}
                for name,f in methods.items():
                    for _ in range(3):f()
                    torch.npu.synchronize()
                    y=f().cpu().double()
                    err=(y-(x.double() if name in ('pack','h2d','d2h') else truth)).abs().max().item()
                    assert err<1e-5,(name,b,err)
                    ww[name]=dict(err=err,us=[])
                repeat=3 if b>=2048 else 8
                for j in range(7):
                    keys=list(methods)
                    rng.shuffle(keys)
                    for name in keys:
                        torch.npu.synchronize()
                        elapsed,_=timing(methods[name],repeat)
                        ww[name]['us'].append(elapsed)
                fixed=baseline@W
                residual=(baseline-torch.relu((fixed+x)/3.)).abs().max().item()
                rows.append(dict(b=b,c=C,it=it,samples=x[0].tolist(),out=baseline[0].tolist(),residual=residual,paths=ww))
                print('done',b,it,flush=True)
    return dict(device=torch.npu.get_device_name(0),threads=torch.get_num_threads(),rows=rows)
def check(d):
    for r in d['rows']:
        c=r['c']
        x=[0.]*c
        for _ in range(r['it']):
            p=[0.,*x,0.]
            x=[max(0.,(f+p[i]+p[i+2])/3.) for i,f in enumerate(r['samples'])]
        assert max(abs(x-y) for x,y in zip(x,r['out']))<1.e-5
        assert all(row['err']<1.e-5 and len(row['us'])==7 for row in r['paths'].values())
        print(r['b'],r['it'],round(r['residual'],6),*(round(statistics.median(v['us']),2) for v in r['paths'].values()))
if __name__=='__main__':
    saved='--records' in sys.argv
    d=json.loads(P.read_text()) if saved else run()
    check(d)
    if not saved:P.write_text(json.dumps(d,indent=2)+'\n')
