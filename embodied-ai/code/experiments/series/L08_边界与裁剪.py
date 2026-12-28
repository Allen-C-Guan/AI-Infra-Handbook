"""Compare scalar reference with real RLinf functions on CPU, optionally on NPU."""
from pathlib import Path
import json
import math
import sys

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"results/series/L08.json"


def reference(last_b, lam=.8):
    # Recursion cuts at every record boundary. A nonterminal cutoff still bootstraps.
    v=[.4,.5,.6,.7]
    results=[]
    for ok in (True,False):
        rewards=[0.,.2,1. if ok else 0.]
        b=[1.,1.,0. if ok else last_b]
        carry=[1.,1.,0.]
        delta=[rewards[i]+.9*b[i]*v[i+1]-v[i] for i in range(3)]
        adv=[0.]*4
        for i in (2,1,0):
            adv[i]=delta[i]+.9*lam*carry[i]*adv[i+1]
        results.append(dict(delta=delta,adv=adv[:3],targets=[a+w for a,w in zip(adv,v)][:3]))
    return results


def clip_reference(low=.2,high=.2):
    ratios=[.7,1.3,.7,1.3]
    adv=[1,1,-1,-1]
    first=[r*a for r,a in zip(ratios,adv)]
    second=[max(1-low,min(1+high,r))*a for r,a in zip(ratios,adv)]
    return dict(loss=-sum(map(min,first,second))/4,
                grad=[-f/4 if f<s else 0. for f,s in zip(first,second)])


def evaluate(device):
    import torch
    import rlinf
    from rlinf.algorithms.advantages import compute_gae_advantages_and_returns
    from rlinf.algorithms.losses import compute_ppo_actor_loss
    run={}
    for terminal,desc in [(False,'boundary'),(True,'wrong')]:
        rewards=torch.tensor([[0.,0.],[.2,.2],[1.,0.]],device=device)
        values=torch.tensor([[.4,.4],[.5,.5],[.6,.6],[.7,.7]],device=device)
        dones=torch.tensor([[False,False]]*3+[[True,terminal]],device=device)
        mask=torch.ones_like(rewards,dtype=torch.bool)
        adv,tgt=compute_gae_advantages_and_returns(rewards=rewards,values=values,dones=dones,
            loss_mask=mask,gamma=.9,gae_lambda=.8,normalize_advantages=False,normalize_returns=False)
        run[desc]=dict(adv=adv.T.cpu().tolist(),targets=tgt.T.cpu().tolist())
    old=torch.full((4,1),math.log(.5),device=device)
    new=(old+torch.tensor([[.7],[1.3],[.7],[1.3]],device=device).log()).requires_grad_()
    loss,metrics=compute_ppo_actor_loss(logprobs=new,old_logprobs=old,advantages=torch.tensor(
        [[1.],[1.],[-1.],[-1.]],device=device),clip_ratio_low=.2,clip_ratio_high=.2,
        loss_mask=torch.ones_like(new,dtype=torch.bool))
    loss.backward()
    run['clip']=dict(loss=loss.item(),grad=new.grad.flatten().cpu().tolist(),
                     fraction=metrics['actor/clip_fraction'].item(),
                     approx_kl=metrics['actor/approx_kl'].item())
    run['device']=device if device=='cpu' else torch.npu.get_device_name(0)
    run['torch']=str(torch.__version__)
    return run


def audit(result):
    for run in result['actual'].values():
        for key in ('boundary','wrong'):
            for col in ('adv','targets'):
                for row,want in zip(run[key][col],result[key],strict=True):
                    assert len(row)==3 and max(abs(a-b) for a,b in zip(row,want[col]))<2e-5
        assert abs(run['clip']['loss']-result['clip']['loss'])<2e-5
        assert abs(run['clip']['fraction']-.5)<2e-5
        assert abs(run['clip']['approx_kl']+.5*math.log(.91))<2e-5
        assert max(abs(a-b) for a,b in zip(run['clip']['grad'],result['clip']['grad'],strict=True))<2e-5


if __name__=='__main__':
    records='--records' in sys.argv
    actual=(json.loads(OUT.read_text())['actual'] if records else
            {d:evaluate(d) for d in (['cpu','npu:0'] if '--npu' in sys.argv else ['cpu'])})
    result=dict(boundary=reference(1),wrong=reference(0),one_step=reference(1,0),
                whole=reference(1,1),clip=clip_reference(),actual=actual)
    audit(result)
    if not records:
        OUT.parent.mkdir(exist_ok=True,parents=True)
        OUT.write_text(json.dumps(result,indent=2)+'\n')
    print('L08',list(actual),result['boundary'],result['clip'])
