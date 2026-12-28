"""BF16, one stream. Reusing buffers gives delivered payload per second, not HBM counters."""
from pathlib import Path
import json,sys,time,math,statistics,random
P=Path(__file__).resolve().parents[2]/'results/advanced/L36.json'
def throughput(r):
    us=statistics.median(r['device_us'])
    return us,statistics.median(r['wall_us']),r['bytes']/us/1e3,r['flops']/us/1e6,r['flops']/r['bytes']
def run():
    import torch,torch_npu
    torch.npu.set_device(0)
    torch.manual_seed(3106)
    dev='npu:0'
    tp=torch.bfloat16
    records=[]
    def sample(tag,x,y,fn,size,ops,iters):
        for i in range(5):fn()
        torch.npu.synchronize()
        a,b=[torch.npu.Event(enable_timing=True) for _ in range(2)]
        rec=dict(label=tag,shape=list(x.shape),stride=list(x.stride()),out=list(y.shape),
                 bytes=size,flops=ops,inner=iters,device_us=[],wall_us=[])
        for i in range(9):
            begin=time.perf_counter_ns()
            a.record()
            for j in range(iters):fn()
            b.record()
            torch.npu.synchronize()
            rec['wall_us'].append((time.perf_counter_ns()-begin)/1000/iters)
            rec['device_us'].append(a.elapsed_time(b)*1000/iters)
        records.append(rec)
    with torch.no_grad():
        for m,n in [(440,4096),(4096,4096),(16384,8192)]:
            x=torch.randn((m,n),device=dev,dtype=tp)
            y=torch.empty_like(x)
            z=x.t().contiguous()
            for v in (x,z.t()):
                sample('copy' if v.is_contiguous() else 'copyT',v,y,lambda:y.copy_(v),4*m*n,0,32 if m<16000 else 12)
                assert torch.equal(y,x)
            w=torch.randn((m,n),device=dev,dtype=tp)
            sample('add',x,y,lambda:torch.add(x,w,out=y),6*m*n,m*n,24 if m<16000 else 10)
            assert torch.equal(y,x+w)
            del x,y,z,w,v
        order=[(m,4096,11008) for m in [1,8,56,128,256,439,440,441,448,512,1024,2048,4096]]
        order.extend([(440,11008,4096),(440,4096,4096),(4096,4096,4096),(8192,8192,8192)])
        random.Random(3106).shuffle(order)
        for m,k,n in order:
            x=torch.randn(m,k,device=dev,dtype=tp)
            w=torch.randn(n,k,device=dev,dtype=tp)
            y=torch.empty(m,n,device=dev,dtype=tp)
            for mode in (['mm','mmC'] if m==440 else ['mm']):
                b=w.t() if mode=='mm' else w.t().contiguous()
                sample(mode,x,y,lambda:torch.mm(x,b,out=y),2*(m*k+k*n+m*n),2*m*k*n,20 if m<2048 else 8)
                ref=x[:4].cpu().double()@w[:6].cpu().double().t()
                err=(y[:4,:6].cpu().double()-ref).abs()
                assert torch.all(err<=0.02+0.006*ref.abs()),(m,n,k,ref,err)
                records[-1].update(b_stride=list(b.stride()),max_sample_err=err.max().item())
    return dict(device=torch.npu.get_device_name(0),torch=str(torch.__version__),ext=str(torch_npu.__version__),cases=records)
def verify(d):
    for r in d['cases']:
        m,k=r['shape']
        n=r['out'][-1]
        if r['label'].startswith('mm'):
            assert r['bytes']==2*(m*k+k*n+m*n) and r['flops']==2*m*k*n
        else:
            assert r['bytes']==(6 if r['label']=='add' else 4)*m*k
        assert len(r['device_us'])==len(r['wall_us'])==9 and min(r['device_us']+r['wall_us'])>0
        print(r['label'],m,k,n,*(round(v,3) for v in throughput(r)))
    assert len(d['cases'])==29
if __name__=='__main__':
    check='--records' in sys.argv
    d=json.loads(P.read_text()) if check else run()
    verify(d)
    if not check:P.write_text(json.dumps(d,indent=2)+'\n')
