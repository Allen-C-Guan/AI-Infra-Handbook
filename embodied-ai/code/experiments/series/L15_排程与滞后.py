"""Discrete-event teaching model in ms, not a profiler or RL training run."""
from pathlib import Path
import json,sys,statistics

OUT=Path(__file__).resolve().parents[2]/'results/series/L15.json'


def plan(mode,groups=4,swap=18,env=8,slow=None):
    # Each job represents an already intact comparison group, not a single environment.
    assert groups%4==0
    deferred=mode=='colocated'
    mixed=mode=='mixed'
    n=4 if deferred else 2
    free=[0]*4
    ops=[]
    def submit(lane,kind,i,ready,width):
        t=max(free[lane],ready)
        ops.append([lane,kind,i,t,t+width])
        free[lane]=t+width
        return t+width
    completed=[]
    for i in range(groups):
        finish=submit(i%n,'I',i,0,20)
        cost=slow.get(i,env) if slow else env
        completed.append(finish+cost)
    if deferred:
        for lane in range(4):
            submit(lane,'switch',-1,max(completed),swap)
    if mixed:
        for lane in (0,1):submit(lane,'switch',-1,0,swap)
    for i in sorted(range(groups),key=lambda j:(completed[j],j)):
        candidates=range(4) if deferred or mixed else (2,3)
        lane=min(candidates,key=lambda k:(max(free[k],completed[i]),free[k],k))
        submit(lane,'U',i,completed[i],36)
    for lane in range(4):
        seq=[row for row in ops if row[0]==lane]
        assert all(a[-1]<=b[-2] for a,b in zip(seq,seq[1:]))
    # A single update, after all gradient contributions; 8 ms optimizer, 6 ms publication.
    return dict(ms=max(free)+14,finish=completed,ops=ops)


def queue(cap=None,age_limit=None,sync=1,horizon=2400,oldest=False):
    # Two streams of comparably sized groups, hard tasks take longer to finish.
    # At each millisecond commit updates, release finished rollouts, admit to the
    # single trainer, then launch the next group on idle rollout workers.
    workers=[None,None]
    version=0
    busy=0
    pending=[]
    done=[]
    dropped=[]
    pushed=0
    training=None
    events=[]
    for now in range(horizon+1):
        if training and now==busy:
            done.append(training)
            version+=1
            training=None
        candidates=list(enumerate(workers))
        if oldest:candidates.sort(key=lambda row:row[1]['finish'] if row[1] else horizon+100)
        for i,task in candidates:
            if task and task['finish']<=now:
                if cap is not None and len(pending)>=cap:continue
                task['enqueued']=now
                pending.append(task)
                workers[i]=None
                pushed+=1
        if not training:
            while pending:
                job=pending.pop(0)
                job.update(train_start=now,queue_ms=now-job['enqueued'],age_ms=now-job['start'],
                           lag=version-job['behavior'])
                if age_limit is not None and job['lag']>age_limit:
                    dropped.append(job)
                    continue
                training=job
                busy=now+30
                break
        for i,cost in enumerate((25,65)):
            if not workers[i]:
                workers[i]=dict(kind=('easy','hard')[i],behavior=version//sync*sync,start=now,finish=now+cost)
        if now%150==0:events.append([now,len(pending),version,len(dropped)])
    assert pushed==len(done)+len(pending)+len(dropped)+int(training is not None)
    stats=dict(enqueued=pushed,done=len(done),pending=len(pending),active=int(training is not None),
               discarded=len(dropped),hard_done=sum(r['kind']=='hard' for r in done),
               hard_drops=sum(r['kind']=='hard' for r in dropped))
    for name in ('queue_ms','age_ms','lag'):
        stats['mean_'+name]=statistics.mean(r[name] for r in done) if done else None
    return dict(summary=stats,events=events,first=done[:8])


def main():
    plans={}
    for label,kwargs in [('four',{}),('twelve',dict(groups=12)),('slow_switch',dict(swap=60)),
                         ('one_late',dict(slow={0:82})),('four_long_env',dict(env=70))]:
        plans[label]={mode:plan(mode,**kwargs) for mode in ['colocated','split','mixed']}
        print(label,[d['ms'] for d in plans[label].values()])
    queues={}
    for label,kwargs in [('unbounded',{}),('bounded',dict(cap=2)),('older_first',dict(cap=2,oldest=True)),('limit_two',dict(age_limit=2)),
                         ('limit_one',dict(age_limit=1)),('publish_four',dict(cap=2,sync=4))]:
        queues[label]=queue(**kwargs)
        print(label,queues[label]['summary'])
    out=dict(kind='constructed',plans=plans,queues=queues)
    if '--records' in sys.argv:assert out==json.loads(OUT.read_text())
    else:OUT.write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':main()
