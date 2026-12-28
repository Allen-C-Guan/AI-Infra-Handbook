"""Raw paired samples in microseconds. B is injected at a round boundary, not at a fixed wall time."""
from runtime import *
from ports import *
from dataclasses import replace
import random

def independent(work):
    """Scalar reference with no row, plan, stream, or schedule."""
    rows={}
    for r in work:
        for k in r.keys():
            x,v=r.initial
            h=r.origin(k)
            for i in range(1,r.frames+1):
                draw=noise(r,k,i)
                v=(v+sum(draw))*.5
                x+=v
                h=digest([h,i,*draw,x,v])
                rows[f'{k.name}/{i}']=dict(draw=list(draw),history=h,values=[x,v],output=[x],clock=float(i))
    return rows

def loop(dev,work):
    """Direct vector recurrence, one whole request at a time, only private host outputs."""
    frames={};times={};admit={};batches=[]
    for r in work:
        keys=r.keys()
        if r.arrival==0:admit[r.rid]=now()
        states=[r.initial for k in keys];hist=[r.origin(k)for k in keys]
        for i in range(1,r.frames+1):
            draws=[noise(r,k,i)for k in keys]
            x=t.tensor([(*s,*d)for s,d in zip(states,draws)],dtype=t.float32)
            tmp=x[:,:,None].expand(-1,-1,1024).contiguous().to(dev)
            out=transition(tmp,.5).cpu()
            states=out[:,:,0].tolist()
            for j,k in enumerate(keys):
                tag=f'{k.name}/{i}'
                h=digest([hist[j],i,*draws[j],*states[j]])
                hist[j]=h
                frames[tag]=dict(draw=list(draws[j]),history=h,values=states[j],output=states[j][:1],clock=float(i))
                times[tag]=now()
            batches.append([k.name for k in keys])
            if len(batches)==1:
                for q in work:
                    if q.arrival==1:admit[q.rid]=now()
    return now(),frames,times,admit,batches

def sample(dev,work,ports,route,want):
    npu=dev!='cpu'
    if npu:
        t.npu.synchronize()
        base=t.npu.memory_allocated();t.npu.reset_peak_memory_stats()
    if route!='loop':
        # No database or stream creation in the timed interval. No persistent files in these trials.
        rt=Runtime(work,{'two-field':ports[route]},route.split('-')[0],False)
    a=now()
    if route=='loop':
        z,frames,times,admit,batches=loop(dev,work)
        select=None;peak=max(map(len,batches))
    else:
        z=rt.execute()
        times=rt.times;admit=rt.arrivals;batches=rt.waves;peak=rt.mem.peak
        select=[ns/1000 for ns in rt.select_ns]
        frames=rt.store.frames()
        assert not rt.mem.now and not rt.plans.uses
        rt.close()
    assert frames==want
    def us(v):return (v-a)/1000
    summary=dict(first=us(min(times.values())),last=us(max(times.values())),end=us(z),
                 arrivals={k:us(v)for k,v in admit.items()},acks={k:us(v)for k,v in times.items()},
                 select=select,batches=batches,rows=peak,hash=digest(frames))
    if 'B'in admit:summary['short']=(times['B0/1']-admit['B'])/1000
    if npu:
        t.npu.synchronize()
        summary.update(initial=base,delta=t.npu.max_memory_allocated()-base,retained=t.npu.memory_allocated()-base)
    return summary

def bench(dev,seed,one=False):
    w=jobs(seed)
    if one:w=(replace(w[0],frames=1),)
    expected=independent(w)
    names=['loop','serial','fixed','step']
    if dev!='cpu':names+=['fixed-graph','step-graph']
    ports={k:Weather(dev,k.endswith('-graph'))for k in names if k!='loop'}
    cold={k:sample(dev,w,ports,k,expected)for k in names}
    rng=random.Random(seed);order=[];samples={k:[] for k in names}
    for i in range(-3,17):
        rng.shuffle(names)
        order.append(names.copy())
        for k in names:
            x=sample(dev,w,ports,k,expected)
            if i>=0:samples[k].append(x)
    return dict(requests=[asdict(r)for r in w],cold=cold,order=order,warm=3,samples=samples)

def histories(dev,seed):
    w=jobs(seed)
    reports={}
    for mode in [False,True]if dev!='cpu'else [False]:
        port=Weather(dev,mode)
        ports={'two-field':port,'pair':Force(dev)}
        tag='graph'if mode else 'eager'
        group={}
        for policy in ('serial','fixed','step','mixed','gap'):
            mix=policy=='mixed'
            work=w+((extra(seed),)if mix else ())
            if policy=='gap':
                work=(replace(w[0],members=(0,),frames=1),replace(w[1],arrival=0,frames=3))
            rt=Runtime(work,ports,'step'if mix else 'fixed'if policy=='gap'else policy)
            if mix:overlap(rt,Key('F',0))
            else:rt.execute()
            report=rt.report()
            assert set(report['status'].values())=={'delivered'}
            assert {k:v for k,v in report['frames'].items()if not k.startswith('F')}==independent(w if mix else work)
            group[policy]=report
            rt.close()
        reports[tag]=group
    return reports
