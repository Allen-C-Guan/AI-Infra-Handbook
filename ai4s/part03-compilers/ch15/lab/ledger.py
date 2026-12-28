"""Rebuild the cost tables from measured request windows. Do not add compiler metrics twice."""
import math,statistics,json,sys,itertools
from pathlib import Path
def pct(x,p):
    return sorted(x)[math.ceil(len(x)*p)-1]
def stats(xs):
    return dict(n=len(xs),total=sum(xs),p50=statistics.median(xs),p95=pct(xs,.95),p99=pct(xs,.99),peak=max(xs))
def summarize(r):
    first=[q[1]for q in r['first']]
    s=dict(window=stats(first),first_us=first[0],start_us=r['init_us']+sum(first),
           attempts=len(r['metrics']),failed=sum(x['reason'] is not None for x in r['metrics']),
           compiler_us=sum(x['duration_us']or 0 for x in r['metrics']))
    if r['rounds']:
        samples=[v for row in r['rounds']for v in row]
        hot=[[v[1]for v in samples if v[0]==i and not v[3]] for i in range(7)]
        s['per_input']=[statistics.median(z)for z in hot]
        s['hot']=stats([v[1]for v in samples if not v[3]])
        if r['mode']=='bucket':
            s['prepared']=stats([v[1]for v in samples if v[3]])
            paired=[]
            for row in r['rounds']:
                for i in range(7):
                    a,b=sorted((v for v in row if v[0]==i),key=lambda v:v[3])
                    assert not a[3] and b[3]
                    paired.append(a[1]-b[1])
            s['charge']=stats(paired)
    if len(first)==300:
        s['later']=stats(first[100:])
        s['slow_requests']=[(n,q[0])for n,q in enumerate(r['first'])if q[3]]
    if r['blocks']:
        total=s['start_us'];m=0;points=[[0,total]]
        for count,us in r['blocks']:
            total+=us;m+=count
            points.append([m,total])
        s['curve']=points
    return s
def projection(a,b,weights):
    # Further requests AFTER one pass over all seven, linear calibrated estimate only.
    pa=sum(x*v for x,v in zip(a['per_input'],weights))/sum(weights)
    pb=sum(x*v for x,v in zip(b['per_input'],weights))/sum(weights)
    debt=a['start_us']-b['start_us'];saving=pb-pa
    return dict(slope=[pa,pb],debt=debt,first_leading=(debt/saving if debt* saving>0 else None))
def build(runs):
    data={k:summarize(r)for k,r in runs.items()}
    pairs={}
    for k in ('marked','static','auto','eager','bucket'):
        if 'seven_'+k not in data or 'seven_dynamic'not in data:continue
        a=data['seven_'+k];b=data['seven_dynamic']
        r=pairs[k]={}
        if 'curve'in a:
            events=[i for i,((u,v),(w,z))in enumerate(zip(a['curve'],b['curve']))if u==w and v<=z]
            r['lead_blocks']=events
        for name,weights in [('all',[1]*7),('large',[1,1,1,54,1,1,1]),('small',[1,1,1,1,1,54,1])]:
            r[name]=projection(a,b,weights)
    return dict(data=data,versus_dynamic=pairs)
def save(src,out):
    result={k:build(json.loads((src/(k+'.json')).read_text())) for k in ('cpu','npu','order','longtail') if (src/(k+'.json')).exists()}
    with out.open('x')as f:json.dump(result,f,indent=1,allow_nan=False)
if __name__=='__main__':save(*map(Path,sys.argv[1:]))
