"""Measure sensitivity to execution order. Exact powers of two plus a residual."""
from device import *
from bench import framework
def main(folder,seed,build):
    root=Path(folder).resolve();root.mkdir()
    dev,wait,meta=setup(True);lib=library(build)
    # In every column the real sum of the hot row is one.
    data=make('skew')
    x,d,h=data
    x.zero_()
    rows=[(40,41,72),(40,72,41),(40,71,136),(40,72,104),(136,135,40),(40,136,41)]
    for c in range(F):
        p=rows[c%len(rows)]
        x[list(p),c]=t.tensor([16777216.,1.,-16777216.])
    ref=reference(data)[0]
    assert t.equal(ref[5],t.ones(F))
    device=tuple(v.to(dev)for v in data)
    x,d,h=device
    def methods():
        return {k:(lambda f=f:f(x)) for k,f in framework(device,'skew',dev,1).items()if k in ('row','view')}
    z=dict(about=meta,seed=seed,order=rows,reference=ref.tolist(),samples={})
    for flag in [False,True]:
        t.use_deterministic_algorithms(flag)
        jobs=methods()
        if not flag:
            for name in ['cycle','cut32','cut35']:
                b=Bound(lib,'skew',name,x,1)
                jobs[name]=b.run
                if name=='cut32':jobs['atomic']=lambda op=b:op.run(1)
        rng=random.Random(seed);keys=list(jobs)
        wait()
        r=z['samples'][str(flag)]=dict(orders=[],values={k:[]for k in keys})
        for _ in range(41):
            rng.shuffle(keys);r['orders'].append(keys.copy())
            for k in keys:
                val=jobs[k]();wait()
                v=val.cpu()
                assert not v[:5].any()and not v[6:].any() and t.isfinite(v).all()
                r['values'][k].append(v[5].tolist())
        print('ORDER',flag,[(k,v[0][:6],len(set(map(tuple,v))))for k,v in r['values'].items()],flush=True)
    t.use_deterministic_algorithms(False)
    save(root/'rounds.json',z)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),sys.argv[3])
