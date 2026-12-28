"""Ordered linear RGB input fragments on one NPU. Tests an associative composition and its limits."""
from pathlib import Path
import json,statistics,sys,time,random
P=Path(__file__).resolve().parents[2]/'results/advanced/L48-npu.json'
def run():
    import torch,torch_npu
    torch.npu.set_device(0)
    torch.manual_seed(4814)
    rng=random.Random(4814)
    def local(alpha,colors):
        t=(1-alpha).cumprod(-1)
        w=torch.cat([torch.ones_like(t[...,:1]),t[...,:-1]],-1)*alpha
        return (colors*w[...,None]).sum(-2),t[...,-1]
    rows=[]
    for n in (16,128,512):
        a=torch.rand(2048,n)*.04
        c=torch.rand(2048,n,3)
        rgb,trans=local(a.double(),c.double())
        gold=rgb+.18*trans[:,None]
        alpha,colors=a.npu(),c.npu()
        def all_at_once():
            val,tr=local(alpha,colors)
            return val+.18*tr[:,None]
        def block():
            val,tr=local(alpha.reshape(2048,-1,16),colors.reshape(2048,-1,16,3))
            partial=tr.cumprod(-1)
            w=torch.cat((torch.ones_like(partial[:,:1]),partial[:,:-1]),-1)
            return (w[...,None]*val).sum(-2)+.18*partial[:,-1:]
        options=[('prefix',all_at_once),('blocks',block)]
        rec={}
        for key,f in options:
            for _ in range(4):f()
            torch.npu.synchronize()
            torch.npu.reset_peak_memory_stats()
            init=torch.npu.memory_allocated()
            y=f()
            torch.npu.synchronize()
            peak=torch.npu.max_memory_allocated()-init
            err=(gold-y.cpu().double()).abs().max().item()
            print(n,key,err,flush=True)
            del y
            rec[key]=dict(peak=peak,max_abs=err,us=[])
        for i in range(7):
            rng.shuffle(options)
            for key,f in options:
                torch.npu.synchronize()
                start=time.perf_counter_ns()
                for _ in range(10):f()
                torch.npu.synchronize()
                rec[key]['us'].append((time.perf_counter_ns()-start)/10000)
        rows.append(dict(n=n,paths=rec))
    return dict(device=torch.npu.get_device_name(0),rows=rows)
def check(d):
    for row in d['rows']:
        for k,r in row['paths'].items():
            assert r['peak']>0 and len(r['us'])==7 and r['max_abs']<1.e-4
            print(row['n'],k,r['max_abs'],round(statistics.median(r['us']),2),r['peak']/2**20)
if __name__=='__main__':
    saved='--records' in sys.argv
    d=json.loads(P.read_text()) if saved else run()
    check(d)
    if not saved:P.write_text(json.dumps(d,indent=2)+'\n')
