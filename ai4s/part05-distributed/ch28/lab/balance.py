"""Static plans with input and plan already resident. No profiler in the timed path."""
from exchange import *
rules=['node','edges','mixed','scatter']

def assemble(g,i,device,x,h):
    views={};desc={}
    for policy in rules:
        side=choose(g,policy)
        for packing in ('edge','once'):
            plans=build(g,side,packing)
            op=Operator(g,plans,i,device)
            a,dh=input_for(op,x,h)
            name=policy+'_'+packing
            views[name]=(op,a,dh)
            v=report(g,plans)
            del v['tables']
            desc[name]=dict(**v,local_device_plan=op.persistent())
    return views,desc

def markers(views,sync,seed):
    # Inserts device waits between stages and a diagnostic end barrier.
    # On this single host both processes read the same monotonic clock.
    phases=['start','pack','exchange','update','joined']
    events=[];keys=list(views);rng=random.Random(seed)
    for it in range(7):
        rng.shuffle(keys)
        for k in keys:
            op,a,_=views[k]
            sync();dist.barrier();sync()
            stamps=[time.perf_counter_ns()]
            sent=op.packed(a);sync();stamps.append(time.perf_counter_ns())
            borrowed=op.pull(sent);sync();stamps.append(time.perf_counter_ns())
            y=op.finish(a,borrowed,op.weight);sync();stamps.append(time.perf_counter_ns())
            dist.barrier();sync();stamps.append(time.perf_counter_ns())
            events.append([it,k,stamps])
            del sent,borrowed,y
    origin=events[0][2][0]
    return dict(names=phases,origin=str(origin),events=[[j,k,[t-origin for t in s]]for j,k,s in events])
def span(two,case):
    a,b=[q['cases'][case]['timeline']for q in two['ranks']]
    result={}
    for (i,k,x),(j,m,y)in zip(a['events'],b['events'],strict=True):
        assert (i,k)==(j,m)
        x=[v+int(a['origin'])for v in x];y=[v+int(b['origin'])for v in y]
        begin=min(x[0],y[0])
        result.setdefault(k,[]).append([[(v-begin)/1000 for v in w]for w in [x,y]])
    return result
def run(i,n,dev,p,seed,sync):
    assert n==2
    data={}
    sizes=[(2048,8,'hot'),(2048,128,'hot'),(8192,32,'matched'),(8192,32,'hot')]
    for j,(size,c,kind)in enumerate(sizes):
        name=f'{kind}_{size}_{c}';g=ring(size,kind)
        x,h=features(size,c)
        gold=cpu_reference(g,x,h)
        views,desc=assemble(g,i,dev,x,h)
        jobs={};report0={}
        for train in (False,True):
            for label,(op,a,dh)in views.items():
                tag=label+('/back'if train else '/front')
                jobs[tag]=make_task(op,a,dh,train)
        reps=7 if dev=='cpu'else 21
        tm=clocks(jobs,sync,seed+11*j,reps,2)
        m=measure(jobs,sync)if dev!='cpu'else{}
        for key,f in jobs.items():
            label,goal=key.split('/')
            report0[key]=verify_all(f,oracle_for(views[label][0],gold,goal=='back'))
        timeline=markers(views,sync,seed+j)if size==8192 else None
        data[name]=dict(shape=[size,c],spec=g.signature(),input=[stamp(v)for v in (x,h)],
            reference=[stamp(v)for v in gold],results=report0,times=tm,memory=m,plans=desc,timeline=timeline)
        del views,jobs
        print(name,flush=True)
    return dict(cases=data)
if __name__=='__main__':trial(run)
