"""Test the real RLinf PhyAI gateway contract locally, using a synthetic reply."""
import json,sys
from pathlib import Path
from types import SimpleNamespace
from math import isclose
S=Path(__file__).resolve().parents[2]/'results/series'
OUT=S/'L17.json'


def gateway():
    import torch
    from rlinf.workers.rollout.phyai.phyai_embodied_worker import PhyAIGatewayRolloutWorker as Route
    # No server. Only the request constructor and parser are exercised.
    worker=SimpleNamespace(model_cfg=SimpleNamespace(num_action_chunks=8,action_dim=7),_model_name='schema-demo')
    obs=dict(main_images=torch.zeros(2,16,16,3,dtype=torch.uint8),states=torch.zeros(2,8,dtype=torch.float64),
             task_descriptions=['move','hold'],_rlinf_stage_id=3,_rlinf_reset=True)
    payload,state=Route.build_phyai_request(worker,obs,mode='eval')
    assert '_rlinf_stage_id' not in payload['observation']
    assert payload['observation']['states'].dtype==torch.float32
    a=torch.zeros(2,8,7)
    a[0,0,0]=1
    a[1,0,0]=2
    good,extra=Route.parse_phyai_response(worker,dict(actions=a.tolist()),state)
    swapped,_=Route.parse_phyai_response(worker,dict(actions=a.flip(0).tolist()),state)
    assert good[0,0,0]!=swapped[0,0,0] and not extra
    errors={}
    for label,resp in [('missing',{}),('short',dict(actions=a[:,:7].tolist())),
                       ('nan',dict(actions=(a*float('nan')).tolist()))]:
        try:Route.parse_phyai_response(worker,resp,state)
        except RuntimeError as e:errors[label]=str(e)
    try:Route.build_phyai_request(worker,obs,mode='train')
    except NotImplementedError as e:errors['training']=str(e)
    return dict(meta=payload['metadata'],state=state,errors=errors,swapped_first=float(swapped[0,0,0]))


def run():
    frozen='--records' in sys.argv
    gw=json.loads(OUT.read_text())['gateway'] if frozen else gateway()
    assert set(gw['errors'])=={'missing','short','nan','training'} and gw['swapped_first']==2
    loops=json.loads((S/'oft-loop.json').read_text())
    assert len(loops['samples'])==3
    diffs=[max(abs(a-b) for r,s in zip(x['prev'][0],x['now'][0]) for a,b in zip(r,s)) for x in loops['samples']]
    assert max(diffs)==0.
    stale=json.loads((S.parent/'e09_validate.json').read_text())
    assert all(row['ref_max']==0 and row['stale_mae']>0 for row in stale)
    # Single device, FIFO, full batch or timeout. All values are synthetic milliseconds.
    def server(k,timeout):
        arrivals=[0,1,2,11,13,30,31,34]
        now=0
        items=[]
        while len(items)<len(arrivals):
            n=len(items)
            first=arrivals[n]
            boundary=min(first+timeout,arrivals[n+k-1] if n+k<=len(arrivals) else float('inf'))
            start=max(now,boundary)
            r=min(k,sum(t<=start for t in arrivals[n:]))
            now=start+4+2*r
            items.extend([dict(arrival=a,size=r,start=start,end=now,latency=now-a) for a in arrivals[n:n+r]])
        return items
    scenarios={str(k):server(k,6) for k in (1,2,4)}
    result=dict(gateway=gw,oft_max=diffs,smolvla_stale=len(stale),schedules=scenarios)
    if not frozen:OUT.write_text(json.dumps(result,indent=2)+'\n')
    else:assert result==json.loads(OUT.read_text())
    print(gw)
    print({k:[x['latency'] for x in v] for k,v in scenarios.items()})


if __name__=='__main__':run()
