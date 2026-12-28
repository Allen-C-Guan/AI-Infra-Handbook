"""由真实示范核算事件。另两组数据为已知真值的合成对照，无设备依赖。"""
import csv
import json
from pathlib import Path
from math import isclose

ROOT = Path(__file__).resolve().parents[2]


def trace():
    with (ROOT / 'results/episode.csv').open() as f:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    assert [r['frame'] for r in rows] == list(range(135))
    assert all(isclose(r['q1'] - r['q2'], r['gap'], abs_tol=1e-6) for r in rows)
    flips = [i for i in range(1, len(rows)) if rows[i]['g'] != rows[i-1]['g']]
    cross = next(i for i, r in enumerate(rows) if r['gap'] < .04)
    assert flips == [55, 122] and cross == 62
    return dict(kind="exported_demo_1283", command_edges=flips,
                first_below_004=cross, export_interval_s=round(rows[cross]['t']-rows[55]['t'], 5),
                rows=[{k:round(rows[i][k], 6) for k in ('frame','t','q1','q2','gap','z','g')}
                      for i in (54, 55, 60, 61, 62, 73, 90, 122, 134)])


def geometry():
    # A synthetic camera, pixels measured at centers, crop and scale use half pixels.
    fx = fy = 200
    cx = cy = 128
    pts = [(0.08, -0.04, .8), (-.08, .04, .8), (.04, .04, .4)]
    def project(x,y,z):
        return fx*x/z + cx, fy*y/z + cy
    def crop(u,v):
        return (u-32+.5)*.5-.5, (v-16+.5)*.5-.5
    def back(u,v,z):
        return (u-cx)*z/fx, (v-cy)*z/fy, z
    # Camera to base Rz(90°) and translation (0.4,0.2,0.1), metres.
    def forward(x,y,z):
        return .4-y, .2+x, .1+z
    def inverse(x,y,z):
        return y-.2, .4-x, z-.1
    cases = []
    for p in pts:
        u,v = project(*p)
        u1,v1 = crop(u,v)
        c1,c2 = crop(cx,cy)
        z=p[2]
        res = ((u1-c1)*z/(fx*.5),(v1-c2)*z/(fy*.5),z)
        for restored in (res,inverse(*forward(*p)),back(u,v,z)):
            assert all(isclose(x,y,abs_tol=1e-10) for x,y in zip(p,restored))
        wrong = inverse(*p)
        assert max(abs(x-y) for x,y in zip(wrong,forward(*p)))>.1
        cases.append(dict(point=p,pixel=(u,v),cropped=(u1,v1),base=forward(*p),
                          inverted_by_mistake=wrong,stale_intrinsics=back(u1,v1,z)))
    return dict(kind="synthetic", principal_after_crop=crop(cx,cy), cases=cases)


def recurrence(g, lag, n=16):
    last = error = 10.
    history = [error]
    for _ in range(n):
        last, error = error, error - g * (last if lag else error)
        history.append(round(error, 7))
    return history


def timing():
    # Only a command already in the buffer at the tick can run.
    import math
    def tick(ready):
        return 70 + max(0, math.ceil((ready-70)/50))*50
    rows=[]
    for ready in [69,70,71,86,120,121]:
        rows.append(dict(ready=ready,used=tick(ready),used_after_15ms_gain=tick(ready-15)))
    assert [r['used'] for r in rows]==[70,70,120,120,120,170]
    def schedule(latencies):
        start=0
        result=[]
        for i,d in enumerate(latencies):
            obs=i*100
            start=max(obs,start)+d
            result.append(dict(observation=obs,end=start,adopted=tick(start),age=tick(start)-obs))
        return result
    controls = {f"g{g}_lag{lag}":recurrence(g,lag) for g in (.4,.8,1.2) for lag in (0,1)}
    assert controls["g0.8_lag1"][:6] == [10,2,-6,-7.6,-2.8,3.28]
    burst=schedule([60,190,60,60])
    assert [t['age'] for t in burst]==[70,220,170,120]
    return dict(kind="synthetic_ms",slots=rows,burst=burst,feedback_error_mm=controls)


if __name__ == "__main__":
    out=ROOT/'results/series/L01.json'
    out.parent.mkdir(exist_ok=True,parents=True)
    result=dict(events=trace(),geometry=geometry(),timing=timing())
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print('edges',result['events']['command_edges'],'threshold',result['events']['first_below_004'])
    print('K principal point',result['geometry']['principal_after_crop'])
    print('observation ages', [t['age'] for t in result['timing']['burst']])
