"""A rectangular 12 × 8 × 8 batch, RLinf trajectory weighting, same real frozen logits as L13."""
from pathlib import Path
import sys,json
from L13_真实轨迹更新对照 import extract,S
OUT=S/'L13-trajectory.json'


def run(device):
    import torch
    from rlinf.utils.utils import compute_trajectory_loss_mask,add_loss_weights
    from rlinf.algorithms.registry import policy_loss
    ids,old,frozen,advs,used,_=extract(device,91)
    # One uncomputed row at the end of member 7. Pad it only AFTER fixing the group targets.
    def pad(x):
        return torch.cat([x,torch.zeros_like(x[:1])],dim=0)
    ids,old,frozen,advs,used=map(pad,[ids,old,frozen,advs,used])
    done=torch.zeros(13,8,8,dtype=torch.bool)
    lens=used.reshape(8,-1).sum(1).cpu().tolist()
    for b,n in enumerate(lens):done[1+(n-1)//8,b,(n-1)%8]=True
    m,l=compute_trajectory_loss_mask(done,'action_level')
    bf=dict(loss_mask=m,loss_mask_sum=l,dones=done)
    add_loss_weights(bf,reward_type='action_level',reference_length=96,loss_weight=1.)
    assert torch.equal(m.permute(1,0,2).reshape(96,8),used.cpu())
    ratio=bf['loss_mask_ratio'].permute(1,0,2).reshape(96,8).to(device)
    bias=torch.nn.Parameter(torch.zeros(256,device=device))
    def term(a,b):
        pred=(frozen[a:b]+bias).log_softmax(-1).gather(-1,ids[a:b].unsqueeze(-1)).squeeze(-1)
        loss,_=policy_loss(task_type='embodied',loss_type='actor',advantages=advs[a:b],
            logprobs=pred,old_logprobs=old[a:b],loss_mask=used[a:b],loss_mask_ratio=ratio[a:b],
            reward_type='action_level',logprob_type='token_level',clip_ratio_low=.2,clip_ratio_high=.28,single_action_dim=7)
        return loss
    full=term(0,96)
    full.backward()
    true=bias.grad.detach().clone()
    def micro(equal):
        bias.grad=None
        for a,b in ((0,12),(12,96)):
            (term(a,b)*(.5 if equal else (b-a)/96)).backward()
        return (bias.grad-true).abs().max().item()
    correct=micro(False)
    bad=micro(True)
    with torch.no_grad():
        bias.add_(true,alpha=-.1)
        after=term(0,96)
    return dict(lengths=lens,loss=full.item(),after=after.item(),l2=true.norm().item(),grad=true.cpu().tolist(),
                row_error=correct,uniform_error=bad)


if __name__=='__main__':
    recorded='--records' in sys.argv
    data=json.loads(OUT.read_text()) if recorded else {d:run(d) for d in (['cpu','npu:0'] if '--npu' in sys.argv else ['cpu'])}
    for k,r in data.items():
        assert abs(r['loss'])<1e-5 and r['row_error']<1e-6 and r['uniform_error']>1e-4 and r['after']<r['loss']
        print(k,{a:b for a,b in r.items() if a!='grad'})
    if not recorded:OUT.write_text(json.dumps(data,indent=2)+'\n')
