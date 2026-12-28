"""Fixed, synthetic service times in milliseconds for Chapter 10, no device timing."""
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parents[2]/'results/series'


def schedule(mode, infer, count=4):
    # Independent groups. Within a group act follows inference and environment follows act.
    owners={'serial':('s','s','s'),'independent':('h','d','e'),'shared':('h','d','d')}[mode]
    free={}
    intervals=[]
    for cohort in range(count):
        prev=0
        for unit,name,duration in zip(owners,('prepare','infer','advance'),(12,infer,6)):
            start=max(prev,free.get(unit,0))
            prev=start+duration
            free[unit]=prev
            intervals.append([cohort,name,unit,start,prev])
    wall=max(free.values())
    for unit in free:
        jobs=[i for i in intervals if i[2]==unit]
        assert all(x[4]<=y[3] for x,y in zip(jobs,jobs[1:]))
    return dict(intervals=intervals,collect=wall,update=48,publish=12,iteration=wall+48+12)


if __name__=="__main__":
    rows={}
    for mode,expected in [('serial',[228,180]),('independent',[174,126]),('shared',[192,144])]:
        rows[mode]=pair=[schedule(mode,i) for i in (24,12)]
        assert [r['iteration'] for r in pair]==expected
    # A separate synthetic pair: half the service time, different accepted fractions.
    result=dict(kind="synthetic_ms",cases=rows,
                time_to_target_s=[t*n/1000 for t,n in [(192,100),(144,150)]])
    ROOT.mkdir(exist_ok=True,parents=True)
    (ROOT/'L06.json').write_text(json.dumps(result,indent=2)+'\n')
    print([(m,[r['iteration'] for r in rows[m]]) for m in rows],result['time_to_target_s'])
