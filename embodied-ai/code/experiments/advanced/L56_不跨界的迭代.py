"""Ascend tensor and graph checks, against L54 Warp CPU values and the L56 recurrence."""
import sys,json,random,time,statistics
from pathlib import Path
S=Path(__file__).resolve().parents[2]/'results/advanced'
P=S/'L56-graph.json'
def run():
    import torch,torch_npu
    torch.npu.set_device(0)
    dev='npu:0'
    torch.manual_seed(7156)
    rng=random.Random(7156)
    x,v,a=[torch.tensor(r,requires_grad=True,device=dev) for r in ([1.,.01,.5],[-.5,-1.,1.],[2.,0.,-2.])]
    y=torch.maximum(torch.zeros_like(x),x+(v+a*.125)*.125)
    loss=y.square().sum()/2
    grad=[t.cpu().tolist() for t in torch.autograd.grad(loss,(x,v,a))]
    counts=[]
    for span in (1,128):
        owners=torch.arange(0,2048,span).repeat_interleave(32*span).to(dev)
        z=torch.zeros(2048,device=dev).index_add_(0,owners,torch.full((65536,),.125,device=dev)).cpu()
        assert ((z[::span]==4*span).all()) and z.sum()==8192.
        counts.append([int((z!=0).sum()),z.max().item()])
    records=[]
    with torch.no_grad():
        W=torch.zeros((32,32))
        i=torch.arange(31)
        W[i,i+1]=W[i+1,i]=1.
        W=W.to(dev)
        for b in [8,128,2048,32768]:
            rhs=torch.randn(b,32,device=dev)
            buf=torch.empty_like(rhs)
            def fn():
                z=torch.zeros_like(buf)
                for _ in range(16):z=torch.relu((buf+z@W)*(1./3.))
                return z
            buf.copy_(rhs)
            stream=torch.npu.Stream()
            stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(stream):
                for _ in range(4):fn()
            torch.npu.synchronize()
            graph=torch.npu.NPUGraph()
            start=time.perf_counter_ns()
            with torch.npu.graph(graph,stream=stream):out=fn()
            torch.npu.synchronize()
            duration=(time.perf_counter_ns()-start)/1e6
            def replay():
                buf.copy_(rhs)
                graph.replay()
                return out
            def regular():
                buf.copy_(rhs)
                return fn()
            def host():
                buf.copy_(cpu)
                graph.replay()
                return out.cpu()
            err=[]
            for j in range(3):
                rhs.normal_()
                cpu=rhs.cpu()
                actual=replay().clone()
                err.extend([(actual-regular()).abs().max().item(),(host()-actual.cpu()).abs().max().item()])
            row=dict(b=b,ms=duration,err=err,graph=[],direct=[],cpu=[])
            methods=[('graph',replay),('direct',regular),('cpu',host)]
            for j in range(7):
                rng.shuffle(methods)
                for name,func in methods:
                    torch.npu.synchronize()
                    t=time.perf_counter_ns()
                    for _ in range(12):func()
                    torch.npu.synchronize()
                    row[name].append((time.perf_counter_ns()-t)/12000.)
            records.append(row)
            del out,graph
    return dict(device=torch.npu.get_device_name(0),grad=dict(y=y.detach().cpu().tolist(),adj=grad,loss=loss.item()),contacts=counts,rows=records)
def check(d):
    assert d['grad']==json.loads((S/'L54.json').read_text())['data'][0]['grad']
    assert d['contacts']==[[2048,4.],[16,512.]]
    for r in d['rows']:
        assert max(r['err'])<1.e-5
        print(r['b'],round(r['ms'],3),max(r['err']),*(round(statistics.median(r[k]),3) for k in ('direct','graph','cpu')))
if __name__=='__main__':
    saved='--records' in sys.argv
    d=json.loads(P.read_text()) if saved else run()
    check(d)
    if not saved:P.write_text(json.dumps(d,indent=2)+'\n')
