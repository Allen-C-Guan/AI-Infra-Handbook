"""Contrast lifetime of a sorted plan on a static graph and changing destinations."""
from pathlib import Path
import json,sys,random,time,statistics
import torch
from ops import table,segmented,add,reference

def frames(kind):
    gen=torch.Generator().manual_seed(433)
    n,e,d=512,4096,24
    a=torch.randint(-8,9,(n,d),generator=gen).float()/8
    # The same degree profile. Multiplicity eight, input order shuffled.
    dst=torch.arange(n).repeat_interleave(e//n)
    fixed=dst[torch.randperm(e,generator=gen)]
    group=[]
    for i in range(8):
        idx=fixed if kind=='static' else fixed[torch.randperm(e,generator=gen)]
        s=torch.randint(-8,9,(e,d),generator=gen).float()/8
        group.append((idx,s))
    return a,group

def batch(kind):
    base,group=frames(kind)
    n=len(base);first=table(group[0][0],n)
    ref=[reference(base,i,s).float() for i,s in group]
    def submit(mode):
        # All eight outputs belong to the contract. Inputs and static identity are producer-owned.
        results=[]
        cache=None
        for index,s in group:
            if mode=='native':
                y=add(base,index,s)
            elif mode=='stale':
                y=segmented(base,s,first)
            else:
                if mode=='every' or cache is None:
                    cache=table(index,n)
                y=segmented(base,s,cache)
            results.append(y)
        return results
    invalid=submit('stale')
    missed=[j for j,(a,b)in enumerate(zip(invalid,ref)) if not torch.equal(a,b)]
    if kind=='static':assert not missed
    else:assert missed==list(range(1,8))
    plans=['native','every']+(['once'] if kind=='static' else [])
    def timed(name,count):
        begin=time.perf_counter_ns()
        for _ in range(count):submit(name)
        return (time.perf_counter_ns()-begin)/count/1000
    # The first observation is a first call of the timing loop, not process cold start.
    initial={mode:timed(mode,1) for mode in plans}
    for mode in plans:
        for a,b in zip(submit(mode),ref):assert torch.equal(a,b)
        for _ in range(5):submit(mode)
    rng=random.Random(434)
    raw={k:[]for k in plans};orders=[]
    for _ in range(21):
        names=rng.sample(plans,len(plans));orders.append(names)
        for name in names:raw[name].append(timed(name,3))
    return dict(stale_frames=missed,initial=initial,orders=orders,raw_us=raw,
                quartiles={k:statistics.quantiles(v,n=4,method='inclusive')for k,v in raw.items()},
                delta={k:statistics.median([a-b for a,b in zip(raw['native'],raw[k])])for k in plans[1:]})
if __name__=='__main__':
    torch.set_num_threads(1)
    with torch.inference_mode():
        out={k:batch(k) for k in ('static','changing')}
    with Path(sys.argv[1]).open('x') as f:json.dump(out,f,indent=1)
    for k,b in out.items():print(k,b['quartiles'],b['delta'])
