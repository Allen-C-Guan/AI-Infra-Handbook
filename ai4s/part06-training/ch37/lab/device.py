"""Which intervals overlap on the measured small step? Only compare events from one device."""
from decimal import Decimal as D
from pathlib import Path
import csv,json
from world import *
def extract(dest):
    f,=dest.rglob('trace_view.json');table=f.with_name('kernel_details.csv')
    events=json.loads(f.read_text(),parse_float=str)
    wire=sorted([e for e in events if e.get('ph')=='X'and e['name'].startswith('hcom_')],key=lambda x:D(x['ts']))
    with table.open() as stream:
        rows=sorted(csv.DictReader(stream),key=lambda z:D(z['Start Time(us)']))
    start=min(D(rows[0]['Start Time(us)']),D(wire[0]['ts']))
    def delta(u):return str(D(u)-start)
    calls=[[e['name'],delta(e['ts']),str(e['dur']),e['args'].get('count')]for e in wire]
    ops=[[e['Type'],delta(e['Start Time(us)']),e['Duration(us)'],e['Input Shapes'],e['Stream ID']]for e in rows]
    return dict(csv=sha(table.read_bytes()),trace=sha(f.read_bytes()),ops=ops,calls=calls)
def profile(dev,path,sync,job):
    import torch_npu
    api=torch_npu.profiler
    sync();dist.barrier();sync()
    with api.profile(activities=[api.ProfilerActivity.CPU,api.ProfilerActivity.NPU],
           record_shapes=True,schedule=api.schedule(wait=0,warmup=1,active=1,repeat=1),
           experimental_config=api._ExperimentalConfig(profiler_level=api.ProfilerLevel.Level1),
           on_trace_ready=api.tensorboard_trace_handler(str(path)))as prof:
        for _ in range(2):
            for k in range(3):
                sync();dist.barrier();sync()
                job();sync()
            prof.step()
    return extract(path)

def intersections(z):
    def span(row):
        a,b=(int(D(q)*1000)for q in row[1:3])
        return a,a+b
    marks=[span(r)for r in z['calls'] if r[3]==1]
    assert len(marks)==3
    records=[]
    for j,(_,lo)in enumerate(marks):
        hi=marks[j+1][0]if j+1<len(marks)else float('inf')
        c=[r for r in z['calls']if lo<=span(r)[0]<hi and r[3]!=1]
        g=[r for r in z['ops']if lo<=span(r)[0]<hi and r[0]=='BatchMatMulV3']
        assert len(g)==12 and len(c)==3 and [r[3]for r in c]==[32768,32768,16384]
        a=list(map(span,c));b=list(map(span,g))
        ticks=sorted({v for p in a+b for v in p})
        covers=lambda q,l,r:any(x<=l and r<=y for x,y in q)
        both=sum(v-u for u,v in zip(ticks,ticks[1:]) if covers(a,u,v)and covers(b,u,v))
        records.append(dict(matmul=len(g),comm=[h[0]for h in c],intersection_ns=both))
    return records
