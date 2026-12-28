"""Run only three method bodies at pinned commits with deterministic stand-ins. No server or model."""
from __future__ import annotations
import sys,ast,hashlib,json
from types import SimpleNamespace as NS
from collections import deque
from contextlib import nullcontext
from pathlib import Path
from queue import SimpleQueue
from typing import cast

def methods(root,file,sha,cls,names,**env):
    data=(Path(root)/file).read_bytes()
    if hashlib.sha256(data).hexdigest()!=sha:raise ValueError('source mismatch')
    tree=next(n for n in ast.parse(data).body if isinstance(n,ast.ClassDef)and n.name==cls)
    selected=[n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name in names]
    assert len(selected)==len(names)
    for n in selected:n.decorator_list=[]
    exec(compile(ast.Module(body=selected,type_ignores=[]),file,'exec'),env)
    return NS(**{n.name:env[n.name]for n in selected})

def vl(root):
    m=methods(root,'vllm/v1/engine/core.py','97a0f146fd8011002daccd4a12bf6d4f5395c72d9d9ec48d3c091420b9022e02',
              'EngineCore',['step_with_batch_queue','_process_aborts_queue'])
    log=[];jobs=deque('AB')
    def schedule(_):
        v=jobs.popleft()
        log.append('issue '+v)
        return NS(total_num_scheduled_tokens=1,label=v,pending_structured_output_tokens=False,
                  has_structured_output_spec_decode=False)
    def receive(v):
        if v=='A':core.aborts_queue.put('A')
        log.append('wait '+v)
        return v
    def update(plan,value):
        assert value==plan.label
        log.append('update '+value)
        return value
    core=NS(batch_queue=deque(),batch_queue_size=2,deferred_step=None,
            scheduler=NS(should_schedule=lambda:bool(jobs),schedule=schedule,
                         get_grammar_bitmask=lambda s:s.label,update_from_output=update),
            _should_throttle_prefills=lambda:False,log_error_detail=lambda s:nullcontext(),
            model_executor=NS(execute_model=lambda s,non_block:s.label,sample_tokens=lambda g,non_block:g),
            is_mm_encoder_only=False,is_pooling_model=False,num_executed_steps=0,
            _wait_for_new_request=lambda q:False,_wait_for_output=receive,_untimed_iteration_details=lambda s:None,
            _attach_iteration_details=lambda *x:None,_attach_weight_version=lambda *x:None,aborts_queue=SimpleQueue(),
            abort_requests=lambda ids:log.append('abort '+''.join(ids)))
    core._process_aborts_queue=lambda:m._process_aborts_queue(core)
    returns=[m.step_with_batch_queue(core)for _ in range(3)]
    assert log.index('abort A')+1==log.index('update A')
    return dict(log=log,returns=returns)
def sg(root,early):
    m=methods(root,'python/sglang/srt/managers/scheduler.py','72b71c476e16a04fff0280096f5c8ddf14b88ddbf6320794a4dc9ade4f09f05b',
              'Scheduler',['event_loop_overlap'],InflightStep=lambda a,b:NS(batch=a,result=b),CheckPhase=NS(BUSY=True))
    log=[];q=deque();steps=deque('AB-')
    def pick(**kw):
        v=steps.popleft()
        if not steps:s.gracefully_exit=True
        return NS(batch_to_run=None if v=='-'else [v],running_batch=None)
    def issue(b):
        log.append('issue '+b[0])
        return b[0]
    def update(b,r):
        assert b==[r]
        log.append('update '+r)
    nop=lambda *args:None
    s=NS(gracefully_exit=False,increment_scheduler_iterations=nop,tick_elastic_scale=nop,ingest_requests=nop,
         pause_state=NS(paused=False),last_batch=None,running_batch=None,
         should_process_last_batch_early=lambda last:bool(last)and early,enable_unified_memory=False,
         get_next_batch_to_run=pick,run_batch=issue,_apply_war_barrier=lambda:log.append('barrier'),
         inflight_steps=NS(push=q.append,popleft=q.popleft),process_batch_result=update,
         invariant_checker=NS(run=nop),on_idle=nop)
    m.event_loop_overlap(s)
    assert not q
    return log
if __name__=='__main__':
    a,b,target=sys.argv[1:]
    data=dict(vl=vl(a),normal=sg(b,False),early=sg(b,True))
    with Path(target).open('x')as f:json.dump(data,f,indent=1)
    print(data)
