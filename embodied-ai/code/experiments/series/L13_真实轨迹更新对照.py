"""Real OFT teacher-forced token logits. Train only a small illustrative 256-way logit bias."""
import json
import math
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
S=ROOT/'results/series'
D=ROOT/'data/rlinf/probe'
OUT=S/'L13.json'


def extract(device,cutoff):
    import numpy as np
    import torch
    from rlinf.algorithms.registry import calculate_adv_and_returns
    valid=torch.zeros(12,8,8,dtype=torch.bool)
    reward=torch.zeros(12,8,8)
    dones=torch.zeros(13,8,8,dtype=torch.bool)
    pieces=[]
    scores=[]
    for i in range(8):
        meta=json.loads((S/f'libero/member{i}.json').read_text())
        logits=np.load(D/f'logit{i}.npy')
        step=meta['steps']
        score=5.*int(meta['success'] and (cutoff is None or step<=cutoff))
        scores.append(score)
        reward[(step-1)//8,i,(step-1)%8]=score
        dones[1+(step-1)//8,i,(step-1)%8]=True
        for b in meta['blocks']:
            valid[b['j'],i,:b['m']]=True
            pieces.append((i,b['j'],b['ids'],b['old'],logits[b['j']]))
    assert valid.sum()==729
    cfg=dict(rewards=reward.to(device),dones=dones.to(device),values=None,adv_type='grpo',task_type='embodied',
             group_size=8,reward_type='action_level',loss_mask=valid.to(device),loss_mask_sum=None)
    # No group filter. Both scoring rules enter the same GRPO statistic.
    # In this isolated call calculate_scores creates its accumulator on
    # the default device. Make the default agree with the input device.
    if cutoff is None and device!='cpu':
        try:
            calculate_adv_and_returns(**cfg)
            observed='no exception'
        except RuntimeError as exc:
            if 'same device' not in str(exc):raise
            observed=str(exc).splitlines()[0]
        (S/'L13-device.json').write_text(json.dumps(dict(device=device,unscoped=observed),indent=2)+'\n')
    with torch.device(device):
        adv=calculate_adv_and_returns(**cfg)['advantages'].cpu()
    for i,s in enumerate(scores):
        expected=(s-2.5)/(math.sqrt(50/7)+1e-6) if cutoff is not None else 0.
        assert float((adv[:,i][valid[:,i]]-expected).abs().max())<1e-5
    return (torch.tensor([r[2] for r in pieces],device=device)-31744,
            torch.tensor([r[3] for r in pieces],device=device),
            torch.tensor(np.stack([r[4] for r in pieces]),device=device),
            torch.stack([adv[j,i] for i,j,*_ in pieces]).to(device),
            torch.stack([valid[j,i] for i,j,*_ in pieces]).to(device),scores)


def evaluate(device,cutoff):
    import torch
    from rlinf.algorithms.registry import policy_loss
    ids,old,logits,adv,valid,scores=extract(device,cutoff)
    assert int(valid.sum())==729 and len(ids)==95
    bias=torch.nn.Parameter(torch.zeros(256,device=device))
    def objective(lo,hi,offset):
        probs=(logits[lo:hi]+offset).log_softmax(dim=-1)
        curr=probs.gather(-1,ids[lo:hi].unsqueeze(-1)).squeeze(-1)
        before,weights,mask=old[lo:hi],adv[lo:hi],valid[lo:hi]
        loss,_=policy_loss(task_type='embodied',loss_type='actor',advantages=weights,
           logprobs=curr,old_logprobs=before,loss_mask=mask,reward_type='action_level',
           logprob_type='token_level',clip_ratio_low=.2,clip_ratio_high=.28,single_action_dim=7,
           clip_ratio_c=None)
        r=(curr-before).exp()
        x=weights[...,None]
        summed=-torch.minimum(r*x,r.clamp(.8,1.28)*x)*mask[...,None]
        reference=summed.sum()/mask.sum()
        assert torch.allclose(loss,reference,atol=2e-5,rtol=1e-5),(loss,reference)
        return loss,(curr-before).abs().max(),summed.sum()/mask.sum()/7
    loss,err,per_token=objective(0,len(ids),bias)
    loss.backward()
    g=bias.grad.detach().clone()
    assert err.item()<3e-5
    def micro_batches(weighted):
        bias.grad=None
        for l,h in ((0,12),(12,len(ids))):
            subloss,*_=objective(l,h,bias)
            weight=(valid[l:h].sum()/valid.sum()) if weighted else .5
            (subloss*weight).backward()
        return (bias.grad-g).abs().max().item()
    fine=micro_batches(True)
    wrong=micro_batches(False)
    assert fine<2e-5
    if cutoff is None:assert g.abs().max().item()==0
    else:assert wrong>1e-5
    with torch.no_grad():
        bias.add_(g,alpha=-.1)
        after,_,_=objective(0,len(ids),bias)
    return dict(scores=scores,loss=float(loss.detach()),mean_per_component=float(per_token.detach()),
                old_error=err.item(),grad_l2=g.norm().item(),after=after.item(),
                weighted_micro_max=fine,uniform_micro_max=wrong,
                max_bias=bias.detach().abs().max().item(),
                gradient=g.cpu().tolist())


def check(data):
    for k,d in data.items():
        assert d['binary']['grad_l2']==0 and d['binary']['max_bias']==0
        t=d['illustrative_limit_91']
        assert t['grad_l2']>0 and t['after']<t['loss']
        assert t['weighted_micro_max']<2e-5 and t['uniform_micro_max']>1e-5
        print(k,{a:b for a,b in t.items() if a!='gradient'})
    if 'npu:0' in data:
        for key in data['cpu']:
            x=data['cpu'][key]['gradient']
            y=data['npu:0'][key]['gradient']
            assert max(abs(l-r) for l,r in zip(x,y,strict=True))<3e-5


if __name__=="__main__":
    records='--records' in sys.argv
    if records:
        data=json.loads(OUT.read_text())
    else:
        data={d:dict(binary=evaluate(d,None),illustrative_limit_91=evaluate(d,91))
              for d in (['cpu','npu:0'] if '--npu' in sys.argv else ['cpu'])}
    check(data)
    if not records:OUT.write_text(json.dumps(data,indent=2)+'\n')
