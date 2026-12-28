"""Locate a peak without pricing the synchronization introduced by this probe."""
from world import *
from field import projected,step
def run(i,n,dev,p,seed,sync):
    assert n==2 and dev!='cpu'
    cases={}
    for h,w,c,k in [(128,256,16,256),(256,512,16,256),(256,512,16,1024)]:
        data=make_grid((h,w,c,k))
        gold=ref_grid(*data).chunk(2)[i]
        x=data[0].chunk(2)[i].clone().to(dev);u,v=[z.to(dev)for z in data[1:]]
        for tiles in [1,2,4,8]:
            size=len(x)//tiles
            for _ in range(2):
                trial=step(projected(x,u,v,size if tiles>1 else 0),i)
                equal(trial,gold);del trial
            sync();start=t.npu.memory_allocated()
            rows=[]
            def probe(name,call):
                sync();before=t.npu.memory_allocated();t.npu.reset_peak_memory_stats()
                y=call();sync()
                rows.append([name,before-start,t.npu.max_memory_allocated()-start,t.npu.memory_allocated()-start])
                return y
            if tiles>1:q=probe('empty_q',lambda:t.empty_like(x))
            for j in range(0,len(x),size):
                hi=probe('lift',lambda:x[j:j+size]@u)
                probe('relu',lambda:hi.relu_())
                if tiles==1:q=probe('project',lambda:hi@v)
                else:probe('project_out',lambda:t.mm(hi.flatten(0,1),v,out=q[j:j+size].flatten(0,1)))
                del hi
            send=probe('border',lambda:q[-1 if i==0 else 0].clone())
            both=probe('slots',lambda:q.new_empty(2,w,c))
            probe('collect',lambda:dist.all_gather_into_tensor(both,send.unsqueeze(0)))
            y=probe('center',lambda:q*2)
            probe('above',lambda:y[1:].add_(q[:-1]))
            probe('below',lambda:y[:-1].add_(q[1:]))
            probe('top',lambda:y[0].add_(both[0]if i else q[0]))
            probe('bottom',lambda:y[-1].add_(both[1]if not i else q[-1]))
            probe('divide',lambda:y.mul_(.25))
            del send,both,q
            equal(y,gold);del y;sync()
            assert t.npu.memory_allocated()==start
            cases[f'{h}/{k}/{tiles}']=dict(events=rows,peak=max(v[2]for v in rows))
    # Diagnostic only, outside all timing and all per-stage measurements.
    sample=t.ones((64,256,16),device=dev)
    alloc={}
    backend=t.npu.memory
    for label,op in [('scale',lambda:sample*2),('twice',lambda:sample+sample),('copy',sample.clone)]:
        op();sync()
        backend._record_memory_history(enabled='all',max_entries=64,stacks='python')
        try:
            before=t.npu.memory_allocated();t.npu.reset_peak_memory_stats()
            value=op();sync()
            peak=t.npu.max_memory_allocated()-before
            held=t.npu.memory_allocated()-before
            events=backend._snapshot()['device_traces'][t.npu.current_device()]
            # Keep only allocation sizes and a local ordinal, no addresses or stack information.
            ids={};timeline=[]
            for e in events:
                if e['action'] not in ('alloc','free_requested','free_completed'):continue
                key=ids.setdefault(e['addr'],len(ids))
                timeline.append([e['action'],e['size'],key])
            alloc[label]=dict(peak=peak,held=held,history=timeline)
            del value
        finally:backend._record_memory_history(enabled=None)
    return dict(cases=cases,alloc=alloc)
if __name__=='__main__':trial(run)
