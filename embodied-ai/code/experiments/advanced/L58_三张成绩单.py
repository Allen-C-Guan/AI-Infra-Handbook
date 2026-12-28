"""Freeze actual trajectories, then explicitly simulate a queue. No extrapolation of task quality."""
from pathlib import Path
from statistics import median
import json,hashlib,heapq,sys,math
ROOT=Path(__file__).resolve().parents[2]
A=ROOT/'results/advanced'
P=A/'L58.json'
T=A/'L58-episodes.jsonl'
def read(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def freeze():
    logs=[]
    def emit(task,idx,seed,source,version,setting,seconds,success,status,risk,details):
        logs.append(dict(id=f'{task}-{idx:02}',source=str(source.relative_to(ROOT)),input_sha256=digest(source),seed=seed,
                    version=version,condition=setting,sim_seconds=round(seconds,6),success=success,stop=status,risk=risk,events=details))
    for i in range(8):
        fn=ROOT/f'results/series/libero/member{i}.json'
        r=read(fn)
        t=0
        events=[]
        for b in r['blocks']:
            t+=b['m']
            assert len(b['feedback'])==b['m']
            events.append([b['j'],b['m'],round(t/20,6),b['feedback'][-1]['reward']])
        assert t==r['steps'] and r['success']
        emit('arm',i,r['seed'],fn,'OFT-'+str(r['version']),r['initial'],t/20,True,'goal',['same_initial','nominal_hz20'],events)
    h=read(A/'L57.json')
    for key in ('mild','late','pads'):
        for i,v in enumerate(h['trials'][key]):
            states=[[j+1,s[0],s[1],s[2]] for j,s in enumerate(v['state'])]
            emit('balance-'+key,i,None,A/'L57.json','MuJoCo-'+h['version'],dict(group=key,angle=h['angles'][i]),
                 v['n']*.01,not v['fall'],'tilt_or_height' if v['fall'] else 'horizon',
                 ['fixed_pose','contact_proxy']+(['stale_control'] if key=='late' else []),states)
    nav=read(A/'L58-nav.json')
    for row in nav['rows']:
        emit('nav',row['i'],row['seed'],A/'L58-nav.json','MuJoCo-'+nav['version'],
            [row['start'],row['obstacle'],row['goal']],row['ticks']*.005,row['result']=='goal',row['result'],
            ['failed_attempt'] if row['result']!='goal' else [],row['records'])
    return logs
def plan(workers,accelerators,fastenv,net=1.):
    # Simulated seconds of reservation. One common 0.5 s version barrier; each reset uses a CPU for .25 s.
    # Central FIFO for CPU reset and environment. Hand a request to earliest free resource at its release time.
    steps=[read(ROOT/f'results/series/{"online" if fastenv else "libero"}/member{i}.json')['blocks'] for i in range(8)]
    if fastenv:assert all(all(b['same_'+k] for k in ['tokens','image','state','cmd','feedback']) for world in steps for b in world)
    events=[(.5,i,-1,'cpu') for i in range(8)]
    cpus=[0.]*workers
    cards=[.5]*accelerators
    trace=[]
    end=[0.]*8
    while events:
        ready,i,j,k=heapq.heappop(events)
        machines=cpus if k=='cpu' else cards
        which=min(range(len(machines)),key=machines.__getitem__)
        start=max(machines[which],ready)
        duration=.25 if j<0 else steps[i][j]['env_s'] if k=='cpu' else steps[i][j]['pred_s']*net
        t=start+duration
        machines[which]=t
        trace.append([i,j,k,which,ready,start,t])
        if k=='npu':heapq.heappush(events,(t,i,j,'cpu'))
        elif j+1<len(steps[i]):heapq.heappush(events,(t,i,j+1,'npu'))
        else:end[i]=t
    assert len(trace)==198 and min(end)>0
    assert sum(r["m"] for group in steps for r in group)==729
    t=max(end)
    return dict(workers=workers,accelerators=accelerators,gated=fastenv,scale=net,seconds=t,ends=end,
            cpu_busy=sum(e[-1]-e[-2] for e in trace if e[2]=='cpu'),npu_busy=sum(e[-1]-e[-2] for e in trace if e[2]=='npu'),
            cost=t*(workers+8*accelerators),per_sim=t*(workers+8*accelerators)/36.45,trace=trace)
def run():
    logs=freeze()
    text=''.join(json.dumps(r,sort_keys=True,separators=(',',':'))+'\n' for r in logs)
    assert len({r['id'] for r in logs})==40
    n=read(A/'L58-nav.json')['rows']
    secs=sum(r['ticks']*.005 for r in n)
    ok=sum(r['ticks']*.005 for r in n if r['result']=='goal')
    summary=dict(nav=[secs,ok,sum(median(r['ms']) for r in n)],
        plans=[plan(1,1,False),plan(1,1,True),plan(4,1,True),plan(4,2,True),plan(4,1,True,.5),plan(8,1,True)],
        sha=hashlib.sha256(text.encode()).hexdigest())
    return text,summary
if __name__=='__main__':
    t,s=run()
    print(s['nav'],s['sha'])
    for d in s['plans']:
        print(*(round(d[k],5) for k in ['seconds','cpu_busy','npu_busy','cost','per_sim']),[round(v,3) for v in d['ends']])
    if '--records' in sys.argv:
        assert T.read_text()==t and read(P)==s
    else:
        P.write_text(json.dumps(s,indent=2)+'\n')
        T.write_text(t)
