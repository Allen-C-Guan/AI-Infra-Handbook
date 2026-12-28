"""Observe numeric invariants and execution structure. Run in a different process from timings."""
from pathlib import Path
import torch,sys,json,collections,math
from torch.profiler import profile,ProfilerActivity,record_function
from message import *

def view(p):
    events=sorted(p.events(),key=lambda e:e.time_range.start)
    seq={id(e):i for i,e in enumerate(events,1)}
    out=[]
    for e in events:
        a=e
        while a and not a.name.startswith('field/'):a=a.cpu_parent
        if a is None:continue
        out.append(dict(i=seq[id(e)],name=e.name,parent=seq.get(id(e.cpu_parent)),thread=e.thread,
                        start=e.time_range.start,stop=e.time_range.end,
                        inclusive=e.cpu_time_total,own=e.self_cpu_time_total,
                        delta=e.cpu_memory_usage,self_delta=e.self_cpu_memory_usage,
                        shape=e.input_shapes,scope=a.name))
    return out

def observe():
    layer=Message()
    def request():
        with record_function('field/request'):
            with record_function('field/prepare'):x,w=features(64,16)
            with record_function('field/neighbours'):ij=edges(64,4,'sorted')
            with record_function('field/model'):y=layer(x,ij,w,'cat',mark=True)
            with record_function('field/publish'):
                payload=y.clone()
                metric=payload.square().sum().item()
        return payload,metric
    gold,score=request()
    with profile(activities=[ProfilerActivity.CPU],record_shapes=True,profile_memory=True) as p:
        out,newscore=request()
    torch.testing.assert_close(out,gold,atol=0,rtol=0)
    assert newscore==score
    t=view(p)
    names=collections.Counter(e['name']for e in t)
    assert names['aten::index_select']==2 and names['aten::item']>=1 and names['field/request']==1
    root=t[0];assert root['name']=='field/request'
    assert abs(sum(e['own']for e in t)-root['inclusive'])<1.e-5
    return dict(timeline=t,metric=score,all_inclusive=sum(e['inclusive']for e in t),all_own=sum(e['own']for e in t))

def arithmetic():
    # MAC convention: real 2 FLOPs, complex 8 FLOPs. Includes real zero initialization write for scatter.
    a={}
    def record(name,ops,volume):
        a[name]=dict(operations=ops,logical_bytes=volume,intensity=ops/volume,
                     compute_us=ops/12e6,move_us=volume/600e3)
    record('scatter',18,48+48+72+144)
    torch.manual_seed(331)
    for b in (4,64):
        modes=16;d=64
        x=torch.randn(b,modes,d,dtype=torch.complex64)
        w=torch.randn(modes,d,d,dtype=torch.complex64)
        y=torch.einsum('bmc,mco->bmo',x,w)
        ref=x[0,4].to(torch.complex128)@w[4].to(torch.complex128)
        torch.testing.assert_close(y[0,4].to(torch.complex128),ref,rtol=1.e-5,atol=1.e-5)
        record('mixer'+str(b),8*b*modes*d*d,sum(t.numel()*t.element_size()for t in (x,w,y)))
    n=4096
    x=torch.randn(n,requires_grad=True)
    w=torch.randn(n);g=torch.randn(n)
    y=(w*x).tanh()
    with profile(activities=[ProfilerActivity.CPU],record_shapes=True)as p:
        with record_function('field/coordinate'):
            dx,=torch.autograd.grad(y,x,g)
    names=[e.name for e in p.events()]
    assert 'aten::tanh_backward' in names and 'aten::mul' in names
    torch.testing.assert_close(dx,g*(1-y.detach().square())*w)
    record('coordinate',4*n,24*n)
    record('coordinate_ideal',4*n,16*n)
    return dict(cost=a,coord_ops=names)

def live():
    x,ij,w=tiny()
    m=Message()
    rec={}
    for k in ['cat','split']:
        rows=[]
        y=m(x,ij,w,k,rows)
        assert torch.equal(y,torch.tensor([[3.]*3,[0.]*3,[0.]*3,[-3.]*3]))
        rec[k]=rows
    assert max(a['live']for a in rec['cat'])==504 and max(a['live']for a in rec['split'])==432
    return rec

def sweep(limit=2**20,d=16,k=8):
    report={}
    for mode in ['cat','split']:
        # This search bounds named tensor payload under the published program, not a real OOM limit.
        n=(limit-8*d*d)//(4*d+16*k+4*k*d*(4 if mode=='cat' else 3))
        logs=[]
        for size in (n,n+1):
            x,w=features(size,d);ij=edges(size,k,'sorted')
            rows=[]
            y=Message()(x,ij,w,mode,rows)
            peak=max(t['live']for t in rows)
            assert peak==capacity(size,d,k,mode) and (peak<=limit)==(size==n)
            err=(y.double()-reference(x.double(),w.double(),k)).abs().max().item()
            assert err<1.e-5
            logs.append(dict(size=size,peak=peak,error=err,allowed=peak<=limit))
        report[mode]=logs
    return report

def main():
    torch.set_num_threads(1)
    records=dict(arithmetic=arithmetic())
    with torch.inference_mode():
        records.update(live=live(),sweep=sweep(),trajectory=trajectory(),wide=trajectory(d=64))
        trace=observe()
    folder=Path(sys.argv[1])
    for name,d in [('ledger',records),('trace',trace)]:
        with (folder/(name+'.json')).open('x')as f:json.dump(d,f,indent=1)
    print('capacity',records['sweep'])
    print('entries',len(trace['timeline']),trace['all_inclusive'],trace['all_own'])
if __name__=='__main__':main()
