"""One-command Gym-style task; separate controller, physical record and judge processes."""
from pathlib import Path
import sys,math,json
from bowl_protocol import bank,public,policy,judge,sha,run_case,child,S,contract,LIMIT,FIELDS
P=S/'L65.json'
class Task:
    def __init__(self,case):self.case=case
    def reset(self,*,seed):
        assert seed==self.case['seed']
        self.key=sha([seed,self.case['layer'],0])[:20]
        self.state='ready'
        return public(self.case,self.key),dict(version=1)
    def step(self,action):
        if self.state!='ready' or action['handle']!=self.key:raise ValueError('not current')
        if any(not math.isfinite(action[k]) or abs(action[k])>245 for k in ['pick','place']) or action['high'] not in (140,220):
            raise ValueError('unsupported')
        self.state='done'
        evidence=run_case(self.case,action)
        # API task is one macro command. No privileged end state is passed back to policy.
        return {'handle':self.key,'complete':True},0.,evidence['steps']<=LIMIT,evidence['steps']>LIMIT,{'evidence':evidence}
def event(log,name,data):
    prev=log[-1]['hash'] if log else 'root'
    r=dict(seq=len(log),event=name,data=data,parent=prev)
    log.append(dict(**r,hash=sha(r)))
def run():
    import mujoco
    logs=[]
    for case in bank('dev')[:12]:
        task=Task(case)
        obs,meta=task.reset(seed=case['seed'])
        request=dict(observation=obs)
        log=[]
        event(log,'reset',dict(family=case['family'],layer=case['layer'],obs=obs))
        cmd=child('infer',request)
        event(log,'response',cmd)
        final,_,term,trunc,info=task.step(cmd)
        event(log,'step',dict(end=final,terminated=term,truncated=trunc,record=info['evidence']))
        verdict=child('judge',info['evidence'])
        event(log,'score',verdict)
        logs.append(log)
    return dict(engine=mujoco.__version__,contract_hash=sha(contract()),logs=logs)
def check_chain(log):
    rebuilt=[]
    for item in log:
        event(rebuilt,item['event'],item['data'])
        assert rebuilt[-1]==item
    return rebuilt[-1]['hash']
def faults(log):
    # Make a private event log at the measured transition boundary. No database writes.
    obs=log[0]['data']['obs']
    cmd=log[1]['data']
    assert policy(dict(observation=obs))==cmd
    try:policy(dict(observation=dict(obs,true_bowl=3)))
    except ValueError:pass
    else:raise AssertionError('privileged leak')
    bad=[dict(r) for r in log]
    bad[1]['data']=dict(cmd,pick=cmd['pick']+1)
    try:check_chain(bad)
    except AssertionError:pass
    else:raise AssertionError('tamper undetected')
    # After step but before score, restore from a committed prefix; re-evaluate only.
    prefix=json.loads(json.dumps(log[:3]))
    check_chain(prefix)
    event(prefix,'score',judge(prefix[-1]['data']['record']))
    assert prefix==log
    done={}
    def deliver(msg,t,active):
        if msg['handle']!=active:return 'stale'
        if t>50:return 'timeout'
        if active in done:return 'same' if sha(msg)==done[active] else 'conflict'
        done[active]=sha(msg)
        return 'accept'
    h=cmd['handle']
    a=[deliver(cmd,51,h),deliver(cmd,8,h+'x'),deliver(cmd,24,h),deliver(cmd,25,h),deliver(dict(cmd,place=0),26,h)]
    assert a==['timeout','stale','accept','same','conflict'] and len(done)==1
    return a
def check(d):
    assert d['contract_hash']==sha(contract()) and len(d['logs'])==12
    stats={}
    for log,case in zip(d['logs'],bank('dev')):
        check_chain(log)
        assert [t['event'] for t in log]==['reset','response','step','score']
        assert set(log[0]['data']['obs'])==FIELDS
        assert log[0]['data']['obs']==public(case,sha([case['seed'],case['layer'],0])[:20])
        verdict=log[-1]['data']
        assert verdict==judge(log[-2]['data']['record'])
        k=verdict['reason']
        stats[k]=stats.get(k,0)+1
        assert log[1]['data']['reported']=='complete'
    print('client reported complete',len(d['logs']),'judge',stats,'faults',faults(d['logs'][0]))
if __name__=='__main__':
    records='--records' in sys.argv
    d=json.loads(P.read_text()) if records else run()
    check(d)
    if not records:P.write_text(json.dumps(d,indent=2)+'\n')
