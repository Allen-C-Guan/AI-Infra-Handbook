"""Finite dispatch replay over measured windows. It does not execute a video generator or a cluster."""
import json,sys,heapq
from pathlib import Path
from statistics import median
ROOT=Path(__file__).resolve().parents[2]
D=ROOT/'results'
OUT=D/'advanced/L34.json'
meta=json.loads((D/'advanced/L34-cost.json').read_text())
COST={k:round(1000*median(r['ms'] for r in v)) for k,v in meta['strategy'].items()}
COST['video']=round(1000*median(meta['video_ms']['1']))
def replay(model,pieces,cards=1,split=False,deadline_ms=250,draw=None):
    env={}
    actions=[]
    for i in range(8):
        rows=json.loads((D/f'series/online/member{i}.json').read_text())['blocks']
        for b in rows:env[i,b['j']]=round(b['env_s']*1e6)
        actions.append((0,i,0))
    video=[(j*250000,j,0) for j in range(36)]
    slots=[0]*cards
    used=[0]*cards
    output={}
    complete=[]
    trace=[]
    counts=[0,0]
    def cost(tag):
        if draw is None:return COST[tag]
        if tag=='video':return round(1000*meta['video_ms']['1'][draw%11])
        return round(1000*median(r['ms'] for r in meta['strategy'][tag] if r['trial']==draw%5))
    while actions or video:
        # Peek the next dispatch on each compatible device. Ties are stable by rank.
        choices=[]
        for c,free in enumerate(slots):
            arrivals=[]
            if actions and (not split or c==0):arrivals.append(actions[0][0])
            if video and (not split or c==1):arrivals.append(video[0][0])
            if arrivals:choices.append((max(free,min(arrivals)),c))
        t,c=min(choices)
        if actions and actions[0][0]<=t and (not split or c==0):
            rows=[heapq.heappop(actions)]
            if model=='pair' and actions and actions[0][0]<=t:rows.append(heapq.heappop(actions))
            tag=model if model!='pair' or len(rows)>1 else 'single'
            end=t+cost(tag)
            counts[len(rows)-1]+=1
            for a,i,j in rows:
                assert (i,j) not in output and (j==0 or a==output[i,j-1][1]+env[i,j-1])
                output[i,j]=[a,end]
                if (i,j+1) in env:heapq.heappush(actions,(end+env[i,j],i,j+1))
            trace.append([c,t,end,tag,rows])
        else:
            a,i,n=heapq.heappop(video)
            end=t+cost('video')*(16//pieces)
            if n+1<pieces:heapq.heappush(video,(end,i,n+1))
            else:complete.append(end)
            trace.append([c,t,end,'video',[[a,i,n]]])
        assert t>=slots[c]
        slots[c]=end
        used[c]+=end-t
    assert len(output)==95 and len(complete)==36
    lat=sorted((t-a)/1000 for a,t in output.values())
    return dict(valid=sum(v<=deadline_ms for v in lat),p95=lat[90],worst=lat[-1],batches=counts,
           videos=sum(v<=12000000 for v in complete),video_last=max(complete)/1e6,
           full=max(slots)/1e6,slot_seconds=cards*max(slots)/1e6,busy_s=sum(used)/1e6,
           first=trace[:10],per_room=[sum(t-a<=deadline_ms*1000 for (i,j),(a,t) in output.items() if i==k) for k in range(8)])
def main():
    plans={'direct':('direct',1),'single':('single',1),'dual':('pair',1),'yield':('pair',16),
            'dedicated':('pair',1,2,True),'replica':('pair',16,2,False)}
    results={k:replay(*v) for k,v in plans.items()}
    sensitivity={k:[[r['valid'],r['videos'],r['full']] for j in range(5) for r in [replay(*v,draw=j)]] for k,v in plans.items()}
    before=json.loads((D/'advanced/L34-before.json').read_text())
    faulty={k:[sum(s['error']>1e-4 and s['trial']==j for s in rows) for j in range(5)] for k,rows in before['strategy'].items()}
    assert all(x['error']<=1e-4 for group in meta['strategy'].values() for x in group)
    assert meta['lifetimes']==dict(unowned=False,retained=True) and sum(faulty['pair'])>0
    # Two independent routes. A stale answer must not satisfy the reader's version guard.
    events=[('a',7,8,40,100),('b',8,8,60,60),('c',8,8,70,100)]
    gate={i:'wrong_version' if want!=have else 'expired' if now>=exp else 'ok' for i,want,have,now,exp in events}
    assert gate==dict(a='wrong_version',b='expired',c='ok')
    return dict(time_us=COST,plans=results,sensitivity=sensitivity,before= faulty,gate=gate)
if __name__=='__main__':
    r=main()
    if '--records' in sys.argv:assert json.loads(OUT.read_text())==json.loads(json.dumps(r))
    else:OUT.write_text(json.dumps(r,indent=1)+'\n')
    print(COST,r['before'])
    for k,v in r['plans'].items():print(k,{x:y for x,y in v.items() if x!='first'})
    print(r['sensitivity'])
