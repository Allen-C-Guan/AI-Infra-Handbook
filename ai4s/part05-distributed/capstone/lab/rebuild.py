"""Run in the reader CPU environment. Independently reconstruct every reference output."""
from reference import *
from verify import verify_fresh,read,root
from bench import agenda
from window import schedule
from functools import lru_cache
import sys,json
t.set_num_threads(1)
t.set_num_threads(1)

@lru_cache(maxsize=12)
def oracle(p,seed,train):
    data=field(p,seed)
    return data,exact(p,data,train)
def head(actual,expected):
    assert list(expected.shape)==actual['shape']
    assert t.allclose(t.tensor(actual['head'],dtype=t.float64),expected.flatten()[:6],atol=2e-5,rtol=0)
def test(payload,kind):
    if kind=='observe':return
    rs=payload['ranks']
    for key in rs[0]['cases']:
        q=rs[0]['cases'][key]
        p=Case(**q['case'])
        seed=payload['seed']
        if kind=='check'and p.w==12:seed=0
        train=q['train']if kind=='bench'else (kind=='check'and not p.every)
        if kind=='bench':assert (p,train)==agenda()[key]
        if kind=='window':assert p==schedule()[key]
        data,full=oracle(p,seed,train)
        for i,r in enumerate(rs):
            v=r['cases'][key]
            local=gold(p,full,i,train)
            if kind=='check':
                assert [stamp(a)for a in local]==v['ref']
            if kind=='bench':
                assert [stamp(p.part(a,i).float())for a in data[:3]]+[stamp(data[-1].float())]==v['inputs']
            if kind=='window':
                a=sl(cuts(p.h),i)
                u=data[0]
                edge=t.stack([u[:,a.start-1] if j<i else u[:,a.stop] for j in (i-1,i+1)if 0<=j<=3])
                x=spectral(u[:,a],p.k)
                heads={'comm':edge,'project':x,'dense':x}
            for k,z in v['good' if kind=='check' else 'checks'].items():
                truth=[heads.get(k,full[0][:,a])]if kind=='window'else local
                for f,ref in zip(z['values'],truth,strict=True):head(f,ref)
        if train:direction(p,data)
    print(kind,'CPU references matched',payload['seed'],flush=True)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    if not sys.argv[1:]:raise SystemExit('usage: python rebuild.py RUN_DIR ...')
    for arg in sys.argv[1:]:
        path=Path(arg).resolve()
        verify_fresh(path)
        for f in sorted(path.glob('*.json')):test(read(f),f.stem)
