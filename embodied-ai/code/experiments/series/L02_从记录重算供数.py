"""Reanalyse frozen host/device records and test causal windows without a device."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import csv
import json

BASE = Path(__file__).resolve().parents[2] / "results"


def read(name):
    with (BASE / (name+".csv")).open() as f:
        return list(csv.DictReader(f))


def group(rows,*fields):
    out=defaultdict(list)
    for r in rows:
        out[tuple(r[f] for f in fields)].append(r)
    return out


def window(k, length=135, history=4, horizon=10):
    assert 0<=k<length and history>0 and horizon>0
    def pack(indices):
        return [[min(length-1,max(i,0)),int(0<=i<length)] for i in indices]
    return {"observations":pack(range(k-history+1,k+1)),"actions":pack(range(k,k+horizon))}


def latest(t):
    frames=[("A",80,89),("B",96,121),("C",103,112)]
    ready=[f for f in frames if f[2]<=t]
    return max(ready,key=lambda f:f[1])[0] if ready else None


def main():
    obs=[latest(t) for t in [79,100,115,125]]
    assert obs==[None,"A","C","C"]
    assert sum(k for _,k in window(130)["actions"])==5
    assert window(1)["observations"]==[[0,0],[0,0],[0,1],[1,1]]
    assert [int(read('episode')[i]['global']) for i in (0,55,134)]==[222995,223050,223129]
    for i in range(135):
        assert max(t for t,_ in window(i)['observations'])<=i
    steps=read("steps")
    by=group(steps,'fmt','workers','queue','pin','rep')
    assert len(by)==45
    rates=defaultdict(list)
    waits=defaultdict(list)
    for (*cfg,rep),rows in by.items():
        assert [int(r['i']) for r in rows]==list(range(128))
        span=float(rows[-1]['end_ms'])
        key='/'.join(cfg)
        rates[key].append(8*len(rows)*1000/span)
        waits[key].append(sum(float(s['wait_ms']) for s in rows)*100/span)
    metrics={k:dict(rate=round(median(v),4),wait_pct=round(median(waits[k]),4)) for k,v in rates.items()}
    for r in read("training_summary"):
        m=metrics['/'.join(r[k] for k in ['fmt','workers','queue','pin'])]
        assert float(r["rate"])==m["rate"] and float(r["wait_frac"])==m["wait_pct"]
    reorder=read("reorder")
    for rep,rows in group(reorder,'rep').items():
        assert len({r["digest"] for r in rows})==1
    rates={size:median(float(r['rate']) for r in rows) for (size,),rows in group(reorder,'lookahead').items()}
    traces={}
    for (fmt,),rows in group(read("trace_spans"),'fmt').items():
        traces[fmt]={k:median(float(r[k]) for r in rows) for k in ('wall_us','gap_us','kernel_covered_us')}
    result=dict(rows=len(steps),windows={k:window(k) for k in (1,55,130)},selected=obs,
                step_metrics=metrics,read_rate=rates,reorder_ratio=rates['384']/rates['1'],traces=traces)
    target=BASE/"series/L02.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(result,indent=2)+"\n")
    print(len(steps), len(metrics),round(result['reorder_ratio'],4),traces)


if __name__=="__main__":
    main()
