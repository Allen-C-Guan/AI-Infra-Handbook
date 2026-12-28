"""Warm synchronized NPU round trips and separate allocator readings. No hooks or profiler."""
from subject import *
import random,statistics,time
from extension import setup,installed
def main(path,seed):
    air=setup()
    def wait():t.npu.synchronize()
    def graph_mode(fn):
        return t.compile(fn,fullgraph=True,dynamic=False,backend=air.get_npu_backend())
    z=dict(device=t.npu.get_device_name(0),seed=seed,torch=t.__version__,runs=[])
    for j,(n,e,f) in enumerate(((4,3,2),(128,96,16),(512,6144,32),(2048,24576,64))):
        host=fixture() if j==0 else build(n,e,f)
        check(*host,n)
        xx,ii,nn=host
        xx=xx.requires_grad_()
        gold=direct(xx,ii,nn);gold.backward()
        x,i,l=[v.detach().to('npu:0')for v in host]
        x.requires_grad_()
        wait()
        def check_step(y):
            assert y.item()==gold.item()
            assert x.grad.cpu().equal(xx.grad)
        def call(fn):
            x.grad=None
            wait()
            start=time.perf_counter_ns()
            y=fn(x,i,l)
            y.backward();wait()
            us=(time.perf_counter_ns()-start)/1e3
            check_step(y)
            return us
        def mem(fn):
            x.grad=None;wait()
            t.npu.reset_peak_memory_stats()
            orig=t.npu.memory_allocated()
            y=fn(x,i,l);wait()
            forward=[t.npu.memory_allocated(),t.npu.max_memory_allocated()]
            t.npu.reset_peak_memory_stats()
            y.backward();wait()
            backward=[t.npu.memory_allocated(),t.npu.max_memory_allocated()]
            check_step(y)
            return dict(base=orig,fw=forward,bw=backward)
        t._dynamo.reset()
        jobs=dict(direct=direct,dual=dual,ge=graph_mode(direct),fixed=graph_mode(dual))
        r=dict(n=n,e=e,f=f,loss=gold.item(),grad_sha=hashlib.sha256(xx.grad.numpy().tobytes()).hexdigest())
        order=list(jobs)
        gen=random.Random(seed+j)
        with installed(n,e):
            gen.shuffle(order)
            r['first']={k:call(jobs[k])for k in order}
            for _ in range(6):
                gen.shuffle(order)
                for k in order:call(jobs[k])
            r['mem']={k:mem(jobs[k])for k in order}
            r['us']={k:[]for k in jobs};r['order']=[]
            for _ in range(41):
                gen.shuffle(order);r['order'].append(order.copy())
                for k in order:r['us'][k].append(call(jobs[k]))
        r['median']={k:statistics.median(v)for k,v in r['us'].items()}
        r['pair']={}
        for a,b in [('fixed','ge'),('ge','direct'),('dual','direct'),('fixed','dual')]:
            d=[l-r0 for l,r0 in zip(r['us'][a],r['us'][b])]
            r['pair'][a+'-'+b]=[statistics.median(d),sum(v<0 for v in d)]
        z['runs'].append(r)
        print('TIMED',n,e,f,r['median'],r['pair'],flush=True)
    dump(path,z)
if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
