"""Exact held-out success in the two-step teaching MDP. Costs in synthetic time units."""
from L07_两步抓取 import THETA,GAMMA,enumerate_all
import json,random,sys,statistics
from pathlib import Path
OUT=Path(__file__).resolve().parents[2]/'results/series/L19-learning.json'
BATCH=64
TARGET=.81
LIMIT=120


def train(seed,omit):
    theta=list(THETA)
    stream=random.Random(seed)
    evaluations=[]
    confirmation=None
    for step in range(1,LIMIT+1):
        _,states=enumerate_all(theta)
        group=stream.choices(states,weights=[x['prob'] for x in states],k=BATCH)
        # Everyone computes the same on-policy estimator. The broken collector loses all offset rows.
        take=[r for r in group if not omit or r['bits'][1]]
        for j in range(3):
            theta[j]+=2*sum(r['centered'][j] for r in take)/BATCH
        if step%5==0:
            test=enumerate_all(theta)[0]['J']/GAMMA
            evaluations.append(test)
            if len(evaluations)>1 and min(evaluations[-2:])>=TARGET and confirmation is None:
                confirmation=step
    return dict(seed=seed,success=evaluations,confirm=confirmation)


def main():
    result={}
    for drop in [False,True]:
        runs=[train(80+i,drop) for i in range(32)]
        for name,cost in ([('lost',6)] if drop else [('base',10),('faster',6)]):
            def clock(k):return k*cost+(k//5)*2
            times=[clock(r['confirm']) for r in runs if r['confirm'] is not None]
            result[name]=dict(runs=runs,cost=cost,met=len(times),median_confirmed=statistics.median(times) if times else None,
                         median_end_success=statistics.median(r['success'][-1] for r in runs),
                         cap=clock(LIMIT))
    return result


if __name__=='__main__':
    if "--extended" in sys.argv:
        LIMIT=250
        OUT=OUT.with_name("L19-learning-extended.json")
    r=main()
    if '--records' in sys.argv:assert r==json.loads(OUT.read_text())
    else:OUT.write_text(json.dumps(r,indent=2)+'\n')
    for k,x in r.items():print(k,{a:b for a,b in x.items() if a!='runs'},[v['confirm'] for v in x['runs']])
