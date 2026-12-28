"""Replay measurements and change explicitly constructed planning assumptions. No production data."""
from pathlib import Path
import json,statistics as st,argparse
root=Path(__file__).resolve().parent.parent/'work'
def load(p):return json.loads((root/p).read_text())

def window(a=26.,b=24.,extra=64.,slowdown=1.):
    # b denotes the duration when alone. During overlap B makes slowdown units of progress each ms.
    if min(a,b,extra)<0 or not 0<slowdown<=1:raise ValueError('duration or rate')
    other=min(a,b/slowdown)+max(0,b-a*slowdown)
    return dict(branch=a,other=other,total=extra+4+max(a,other)+6)
def cost(b,build_us=30.,check_us=3.,start_us=12.,steps=12):
    return build_us*(steps-b)-check_us*steps-start_us
def market(percent,volume=2_000_000_000,target=150.,slots=1):
    if not 0<=percent<=100 or slots not in (1,2) or volume<0:raise ValueError('population')
    n=12 if slots==1 else 2
    mean=(percent+(100-percent)*n)/100
    net=round(cost(mean),8)
    return dict(repeated=percent,slots=slots,mean_builds=mean,saving=net,
                qualifies=net>=target,hours=net*volume/3.6e9)
def pair(t,a,b):
    x,y=t['samples'][a],t['samples'][b]
    d=[r[1]-s[1]for r,s in zip(x,y,strict=True)]
    return [len(d),round(st.median(d),4),sum(v>0 for v in d)]
def evidence(group):
    p=load('packet.json')[group]
    x=load(group+'/d-geometry.json')[1]['profiles']['fixed']['rounds']
    graph=load(group+'/d-events.json')
    result=dict(overlaps=[],cache=[])
    for g in graph:
        count=0
        for trial in g['rows']:
            a,b=trial['AB']['a'],trial['AB']['b']
            count+=max(a[0],b[0])<min(a[2],b[2])
        result['overlaps'].append(count)
    for p0 in ('fixed','cat','split'):
        ds=[t['direct-'+p0][1]-t['version-'+p0][1]for t in x]
        result['cache'].append([p0,round(st.median(ds),3),sum(v>0 for v in ds)])
    for k in ['main','other']:
        result[k]=pair(p['rows'][k],'matrix','page')
    result['split']=pair(p['rows']['main'],'whole','split')
    result['projection']=pair(p['infer'],'base','fx')
    result['gradient']=pair(p['train'],'select_base','select_fx')
    return result
def summary(target=150.,mix=80,slots=1,volume=2_000_000_000):
    return dict(fixed=[window(a)for a in [26,6.5,0]],changing=[window(a,18,64,.75)for a in [26,6.5,0]],
                observations={group:evidence(group)for group in ['first','second'] if (root/'packet.json').exists()},
                profiles=[market(x,volume,target,slots)for x in (mix,100-mix)],
                threshold=(cost(0)-target)/30)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--stable',type=int,default=80)
    p.add_argument('--slots',type=int,default=1)
    p.add_argument('--volume',type=int,default=2_000_000_000)
    p.add_argument('--target',type=float,default=150.)
    a=p.parse_args()
    print(json.dumps(summary(a.target,a.stable,a.slots,a.volume),indent=1))
