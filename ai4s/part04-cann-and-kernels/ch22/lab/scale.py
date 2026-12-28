"""Exercise one FFT on a wider request and record allocations of one smaller transform."""
from spectral import *
from route import steps,data

def memory(wait,dev):
    m=t.npu.memory
    jobs=steps(tuple(v.to(dev)for v in data(512)))
    result={}
    for k,fn in jobs.items():
        fn();wait()
        m._record_memory_history(enabled='all',context=None,stacks='python',max_entries=4096)
        try:
            wait();t.npu.reset_peak_memory_stats()
            base=t.npu.memory_allocated()
            y=fn();wait()
            peak=t.npu.max_memory_allocated()-base
            keep=t.npu.memory_allocated()-base
            trace=m._snapshot()['device_traces'][0]
            addresses={}
            def remember(addr):
                if addr not in addresses:addresses[addr]=len(addresses)
                return addresses[addr]
            stream=[[u['action'],remember(u['addr']),u.get('size',0)]for u in trace
                    if 'addr'in u and u['action']in ('alloc','free_requested','free_completed')]
            result[k]=dict(peak=peak,kept=keep,output=remember(y.untyped_storage().data_ptr()),
                           stamp=stamp(y),stream=stream)
        finally:m._record_memory_history(enabled=None)
        print(k,len(stream),peak,keep,stream[:4],flush=True)
        del y
    return result
def one(n,dev,wait,seed):
    # Same weights, input and local branch. No host-to-device work in the timed window.
    b,c=64,32
    base=batch(n,n//2,b,c,c)
    record={};jobs={};r=base.move(dev)
    for m in (16,n//2):
        raw=base._replace(w=base.w[:m])
        a=r._replace(w=r.w[:m])
        tab=basis(n,m,dev)
        with t.no_grad():
            target=reference(raw.move(dtype=t.float64))[0]
            alg={'fft':lambda u=a:layer(u)[0],
                 'direct':lambda u=a,tb=tab:partial(u,tb)[0]}
            record[m]=dict(error={k:diff(fn(),target)for k,fn in alg.items()},
                basis=sum(v.numel()*v.element_size()for v in tab))
            del target
        for k,fn in alg.items():jobs[k+str(m)]=fn
    tm=timing(jobs,wait,seed,19)
    print(n,tm['median'],flush=True)
    return dict(inputs=base.records(),cases=record,times=tm)

def main(root,dev,wait,seed):
    assert dev!='cpu'
    mem=memory(wait,dev)
    return dict(memory=mem,scale={n:one(n,dev,wait,seed+i)for i,n in enumerate((512,2048,4096))})
if __name__=='__main__':serial(main)
