"""Rebuild every attempt from the same window list. A returned short-only result is a failure."""
from step import *
def diagnostic(data,keys,held,dev,name,n,origin,sync):
    values=[]
    def read_point(tag):
        sync()
        tick=time.perf_counter_ns()
        mem=t.npu.memory_allocated()-base if dev!='cpu'else None
        peak=t.npu.max_memory_allocated()-base if dev!='cpu'else None
        values.append([tag,(tick-start)/1e3,mem,peak])
        if dev!='cpu':t.npu.reset_peak_memory_stats()
    w=t.zeros((),device=dev)
    sync();dist.barrier();sync()
    if dev!='cpu':
        base=t.npu.memory_allocated()
        t.npu.reset_peak_memory_stats()
    start=time.perf_counter_ns()
    result=cycle(data,keys,held,dev,name,n,origin,w,read_point)
    del result
    return values
def timing(jobs,seed,dev,sync,reps):
    def one(k):
        sync();dist.barrier();sync()
        if dev!='cpu':
            base=t.npu.memory_allocated()
            t.npu.reset_peak_memory_stats()
        a=time.perf_counter_ns()
        v=jobs[k]()
        sync();u=(time.perf_counter_ns()-a)/1e3
        peak=t.npu.max_memory_allocated()-base if dev!='cpu'else None
        return [u,peak,v['done'],v['near'],v['first'],*v['final']]
    rng=random.Random(seed)
    order=list(jobs)
    rng.shuffle(order)
    initial={k:one(k)for k in order}
    rows={k:[]for k in order}
    orderlog=[]
    for j in range(-2,reps):
        rng.shuffle(order)
        if j>=0:orderlog.append(order[:])
        for k in order:
            v=one(k)
            if j>=0:rows[k].append(v)
    return dict(first=initial,order=orderlog,samples=rows,warm=2)
def probe(i,dev,path,seed,n,origin,sync,measure):
    file=path/f'local{n}-{int(origin)}.h5'
    sizes=build(file,n,seed)
    keys=[2*i+1,2*i]
    with h5py.File(file,'r',rdcc_nbytes=0)as h:
        data=h['series']
        held=t.randint(0,2,(2,n),generator=t.Generator().manual_seed(seed+100+i)).float().to(dev)*2-1
        selected={}
        for route in ('direct','batch'):
            log=[]
            inputs=fetch(data,keys,route,log)
            selected[route]=dict(records=log,verify=verify(inputs,keys))
        assert selected['direct']['verify']==selected['batch']['verify']
        # Deliberately mismatch input and label order, without altering any real file.
        broken=list(inputs);broken[1]=broken[1].flip(0)
        mismatch=int((broken[0].prod(1)*labels(keys[0])!=broken[1]).sum())
        history={k:solve(data,keys,held,dev,k,n,origin,7,True)for k in paths}
        for k in ('direct','batch','replay','compact'):
            assert (history[k]['near'],history[k]['first'])==(2,4),(k,history[k])
        for k in ('local','stale'):assert not history[k]['first']
        diag={};clock=None
        if measure:
            diag={k:diagnostic(data,keys,held,dev,k,n,origin,sync)for k in paths}
            jobs={k:partial(solve,data,keys,held,dev,k,n,origin,7)for k in paths}
            clock=timing(jobs,seed+n,dev,sync,9)
    return dict(n=n,origin=origin,sizes=sizes,keys=keys,selected=selected,
        mismatch=mismatch,history=history,diagnostic=diag,clock=clock)
def run(i,p,dev,path,seed,sync):
    assert p==2
    return dict(cases={f'{n}/{origin}':probe(i,dev,path,seed,n,origin,sync,c)
      for n,origin,c in [(4,128,False),(8192,0,False),(8192,128,True),(65536,128,True)]},
      h5py=h5py.__version__,hdf=h5py.version.hdf5_version)
if __name__=='__main__':trial(run)
