"""Deterministic lesson, plus reanalysis of frozen model traces. No training."""
from itertools import product
from statistics import median
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[2]/"results"


def route():
    y=(2,4,4,2)
    def loss(a,p):
        return p*(a-4)**2+(1-p)*(a+4)**2
    rows={}
    for p in (.5,.75,1):
        a=4*(2*p-1)
        assert all(loss(a,p)<=loss(t/10,p)+1e-10 for t in range(-60,61))
        rows[p]=dict(mean=a,mse=loss(a,p),mse_if_go_right=loss(4,p))
    sign=list(product((-1,1),repeat=len(y)))
    valid=sum(1 for path in sign if len(set(path))==1)
    assert valid==2 and len(sign)==16
    return dict(conditional=rows,independent=valid/len(sign),shared=1.)


def discretize(x,low=-4.,high=4.,n=8):
    width=(high-low)/n
    i=min(n-1,max(0,int((x-low)//width)))
    return i, low+(i+.5)*width


def budget(camera,image,history=1):
    seq=camera*history*(image//16)**2+16+1
    return dict(length=seq,hidden_BF16_bytes=seq*1024*2,attention_pairs=seq**2)


def inspect():
    def read(name):
        return json.loads((ROOT/(name+'.json')).read_text())
    checks=read("e09_validate")
    assert len(checks)==len(set(r["frame"] for r in checks))==12
    assert all(r["ref_max"]==0 and r["stale_mae"]>0 for r in checks)
    by_k=read('e05')['by_k']
    assert all(0<=r['coherent']<=1024 for r in by_k.values())
    return dict(steps={k:[r["coherent"],r["mean_nearest_rmse"]] for k,r in by_k.items()},
                regression=read('e05')['reg'], frames=[r['frame'] for r in checks],
                medians={k:median(r[k] for r in checks) for k in ('eager','updated','stale_mae')},
                worst_updated=max(r['ref_max'] for r in checks),
                min_stale=min(r['stale_mae'] for r in checks))


if __name__=='__main__':
    q={v:discretize(v) for v in [-5,-4,-.01,0,2.2,4,6]}
    assert all(abs(discretize(x/100)[1]-x/100)<=.5+1e-10 for x in range(-400,401))
    p=[budget(*cfg) for cfg in ((1,256),(2,256),(2,512),(2,256,4))]
    assert p[1]['length']==529 and p[2]['length']==2065
    res=dict(lesson=dict(routes=route(),bins=q,tokens=p),frozen=inspect())
    out=ROOT/'series/L03.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res,indent=2)+'\n')
    print(res['frozen'])
