"""Rebuild request dependencies from two collections of real episodes. The scheduler is a model."""
from pathlib import Path
from statistics import median,mean
from math import ceil
import json,heapq,sys,hashlib
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'results/series'
OUT=ROOT/'results/advanced/L20.json'
BASE=53000 # microseconds, an illustrative rounded constant, not a service benchmark

def read(name,scale=1):
    data={}
    for i in range(8):
        ref=json.loads((SOURCE/f'libero/member{i}.json').read_text())
        rec=json.loads((SOURCE/f'{name}/member{i}.json').read_text())
        assert i==ref['member']==rec['member'] and rec['seed']==ref['seed']
        for j,(a,b) in enumerate(zip(ref['blocks'],rec['blocks'],strict=True)):
            assert j==a['j']==b['j'] and a['m']==b['m']==len(a['feedback']) and b['env_s']>0
            if name=='online':
                assert all(b['same_'+k] for k in ('tokens','image','state','cmd','feedback'))
            data[i,j]=dict(used=b['m'],z=round(b['env_s']*1e6/scale))
    return data

def serve(data,service,mode='closed',schedule=None):
    # One work-conserving FCFS server. Tie breaks by member and local step.
    if mode=='closed':q=[(0,i,0) for i,j in data if j==0]
    elif mode=='fixed':q=[(t,i,j) for (i,j),t in schedule.items()]
    elif mode=='burst':q=[(0,i,j) for i,j in data]
    else:raise ValueError(mode)
    heapq.heapify(q)
    free=0
    track={}
    while q:
        a,i,j=heapq.heappop(q)
        b=max(free,a)
        free=b+service
        finish=free+data[i,j]['z']
        track[i,j]=dict(a=a,b=b,d=free,f=finish,lat=free-a)
        if mode=='closed' and (i,j+1) in data:heapq.heappush(q,(finish,i,j+1))
    assert track.keys()==data.keys()
    return track

def stats(d,t):
    edges=[t[i,j]['a']-t[i,j-1]['f'] for i,j in t if j]
    lat=sorted(r['lat'] for r in t.values())
    end=max(r['d'] for r in t.values())
    terminal=max(r['f'] for r in t.values())
    wall=sum(r['d']-r['b'] for r in t.values())
    members=[t[max(k for k in d if k[0]==i)]['f'] for i in range(8)]
    return dict(edges=len(edges),early=sum(x<0 for x in edges),unused_wait=sum(x>0 for x in edges),
                end_us=end,finish_us=terminal,mean_ms=round(mean(lat)/1000,4),
                p95_ms=lat[ceil(.95*len(lat))-1]/1000,rate=round(len(lat)*1e6/end,4),
                duty=round(wall/end,5),active_sum_us=sum(members),span_sum_us=sum(lat)+sum(r['z'] for r in d.values()),
                members_us=members)

def run():
    out={}
    for name,div in [('libero',1),('online',1),('online',10)]:
        d=read(name,div)
        anchor=serve(d,BASE)
        a={k:r['a'] for k,r in anchor.items()}
        assert serve(d,BASE,'fixed',a)==anchor
        row=dict(z_mean_ms=mean(r['z'] for r in d.values())/1e3,steps=sum(r['used'] for r in d.values()),
                 planned=8*len(d),first_us=[d[0,0]['z'],d[1,0]['z']],n=len(d))
        assert row['steps']==729 and row['n']==95
        for s in [26500,53000,106000,180000]:
            tests={}
            for mode in ['closed','fixed','burst']:
                t=serve(d,s,mode,a)
                summary=stats(d,t)
                assert summary['edges']==87
                if mode=='closed':
                    assert not summary['early'] and not summary['unused_wait']
                    assert summary['active_sum_us']==summary['span_sum_us']
                if mode=='burst':assert summary['early']==87
                if mode=='fixed' and s>BASE:assert summary['early']==87
                tests[mode]=summary
            row[str(s)]=tests
        out[name+str(div)]=row
    return dict(kind='measured interleaving costs, simulated request service and arrivals',
                units='integer microseconds unless indicated',reference_us=BASE,loads=out)

if __name__=='__main__':
    d=run()
    if '--records' in sys.argv:assert d==json.loads(OUT.read_text())
    else:OUT.write_text(json.dumps(d,indent=2)+'\n')
    for label,r in d['loads'].items():
        print(label,r['first_us'],r['z_mean_ms'])
        for k in ('26500','53000','106000','180000'):
            for mode,t in r[k].items():
                print(k,mode,*[t[h] for h in ('rate','finish_us','mean_ms','p95_ms','duty','early','unused_wait')])
