"""Run unmodified EmbodiedRunner._run_steps with recording test doubles, no Ray/NPU."""
from pathlib import Path
from contextlib import nullcontext
import sys,json

OUT=Path(__file__).resolve().parents[2]/'results/series/runner.json'


def observe(interval,prefetch):
    from rlinf.runners.embodied_runner import EmbodiedRunner
    log=[]
    class Ticket:
        def __init__(self,owner):self.owner=owner
        def wait(self):
            log.append(self.owner+' wait')
            return [0]
    class RecordingGroup:
        def __init__(self,name):self.name=name
        def __getattr__(self,method):
            def dispatch(*args,**kwargs):
                desc=self.name+'.'+method
                log.append(desc)
                return Ticket(desc)
            return dispatch
    r=object.__new__(EmbodiedRunner)
    r.actor,r.env,r.rollout=[RecordingGroup(n) for n in ('actor','env','rollout')]
    r._rollout_data_worker=r.rollout
    r.max_steps=3
    r.global_step=0
    r.weight_sync_interval=interval
    r.overlap_env_bootstrap=prefetch
    r._session_rollout_offload=False
    r.reward=r.session_server=None
    r.actor_channel,r.env_channel,r.rollout_channel,r.reward_channel='A','E','R',None
    r.timer=lambda *a,**k:nullcontext()
    r._should_profile_step=lambda x:False
    r._maybe_eval_and_checkpoint=lambda x:{}
    r._log_step_metrics=lambda **kw: log.append('end'+str(kw['step']))
    r._run_steps(0,0.)
    return log


def check(d):
    for k,lst in d.items():
        assert lst.count('actor.run_training wait')==3
        assert lst.count('actor.sync_model_to_rollout')==(3 if k=='each' else 2)
        assert lst.index('env.interact')<lst.index('rollout.generate')<lst.index('actor.recv_rollout_trajectories wait')
        assert lst.count('env.prefetch_train_bootstrap')==(2 if k=='overlap' else 0)
        if k=='overlap':
            assert lst.index('actor.run_training')<lst.index('env.prefetch_train_bootstrap')<lst.index('actor.run_training wait')
        assert lst[-1]=='end2'


if __name__=='__main__':
    frozen='--records' in sys.argv
    data=json.loads(OUT.read_text()) if frozen else dict(each=observe(1,False),spaced=observe(2,False),overlap=observe(2,True))
    check(data)
    if not frozen:OUT.write_text(json.dumps(data,indent=2)+'\n')
    print('call counts', {k:len(v) for k,v in data.items()})
