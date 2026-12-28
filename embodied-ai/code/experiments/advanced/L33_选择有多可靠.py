"""Paired resampling by input frame (not by action element) and finite-window replay."""
import sys,json,random,math
from pathlib import Path
from statistics import median,mean
BASE=Path(__file__).resolve().parents[2]/'results/advanced'
OUT=BASE/'L33-assess.json'
def compare(rows,a,b):
    times={(r['frame'],r['rep'],r['k']):r['ms'] for r in rows}
    diff={i:median(times[i,j,a]-times[i,j,b] for j in range(4)) for i in sorted({r['frame'] for r in rows})}
    vals=list(diff.values())
    rng=random.Random(392)
    remixed=sorted(mean(rng.choices(vals,k=len(vals))) for _ in range(4000))
    return dict(ms=vals,mean=mean(vals),range=[remixed[99],remixed[3899]],wins=sum(x>0 for x in vals))

def window(rows,k,arrivals,shapes):
    times=[r['ms'] for r in rows if r['k']==k]
    fallback=[r['ms'] for r in rows if r['k']==0]
    out=[]
    free=0.
    for i,a in enumerate(arrivals):
        # New bucket requests have no validated plan. Cost is an illustrative eager proxy for this replay.
        use=times if shapes[i]==1 else fallback
        start=max(a,free)
        free=start+use[i%len(use)]
        out.append(free-a)
    return dict(n=len(out),miss=shapes.count(2),ontime=sum(x<=150 for x in out),max=max(out),mean=mean(out))

def compute():
    d=json.loads((BASE/'L33.json').read_text())
    win=d['winner']
    hold=d['hold']
    r=dict(eager=compare(hold,0,win),manual=compare(hold,1,win))
    for j in (1,2,4):
        rows=[t for t in d['tune'] if t['rep']<j]
        r[f'selected{j}']=min((median(t['ms'] for t in rows if t['k']==k),k) for k in (1,2,5))[1]
    def ms(k):return median(t['ms'] for t in hold if t['k']==k)
    r['payback_eager']=math.floor(d['search_ms']/(ms(0)-ms(win)))+1
    r['payback_manual']=None if ms(1)<=ms(win) else math.floor(d['search_ms']/(ms(1)-ms(win)))+1
    for pattern in ['uniform','burst']:
        a=[i*90 if pattern=='uniform' else (i//4)*360+[0,12,30,35][i%4] for i in range(32)]
        for unseen in [False,True]:
            shapes=[2 if unseen and i%8==2 else 1 for i in range(32)]
            r[pattern+str(unseen)]=window(hold,win,a,shapes)
    second=json.loads((BASE/'L33-repeat.json').read_text())
    r['repeat_manual']=compare(second['hold'],1,second['winner'])
    return r

if __name__=='__main__':
    d=compute()
    if '--records' in sys.argv:assert d==json.loads(OUT.read_text())
    else:OUT.write_text(json.dumps(d,indent=2)+'\n')
    for k,v in d.items():print(k,v)
