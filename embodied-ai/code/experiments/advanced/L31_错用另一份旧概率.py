"""Frozen real logits with the controlled L13 labels. Change only how old scores are supplied."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/series'))
from L13_真实轨迹更新对照 import extract
OUT=ROOT/'results/advanced/L31-grad.json'

def case(device):
    import torch
    from rlinf.algorithms.registry import policy_loss
    ids,old,frozen,adv,valid,_=extract(device,91)
    beta=torch.zeros(256,device=device,requires_grad=True)
    def selected(logit):
        return logit.log_softmax(-1).gather(-1,ids.unsqueeze(-1)).squeeze(-1)
    def grad(base):
        beta.grad=None
        current=selected(frozen+beta)
        obj,_=policy_loss(task_type='embodied',loss_type='actor',advantages=adv,
            logprobs=current,old_logprobs=base,loss_mask=valid,reward_type='action_level',
            logprob_type='token_level',clip_ratio_low=.2,clip_ratio_high=.28,single_action_dim=7)
        obj.backward()
        ratio=(current-base).exp()
        clipped=(((ratio>1.28)&(adv[...,None]>0))|((ratio<.8)&(adv[...,None]<0)))&valid[...,None]
        return beta.grad.detach().clone(),dict(loss=float(obj.detach()),grad_norm=beta.grad.norm().item(),
                         active=int(clipped.sum()),n=int(valid.sum())*7)
    g,summary=grad(old)
    out={'reference':summary}
    for mode,l in [('same',selected(frozen)),('temperature',selected(frozen*.8)),('other_row',old.roll(1,0))]:
        d,r=grad(l)
        r['diff']=float((g-d).abs().max())
        r['relative_l2']=float((g-d).norm()/g.norm())
        out[mode]=r
    return out

if __name__=='__main__':
    saved='--records' in sys.argv
    r=json.loads(OUT.read_text()) if saved else {d:case(d) for d in (['cpu','npu:0'] if '--npu' in sys.argv else ['cpu'])}
    for d,v in r.items():
        print(d,v)
        assert v['reference']['n']==5103 and v['same']['diff']<1e-6
        assert v['temperature']['diff']>1e-4 and v['temperature']['active']>0
        assert v['other_row']['diff']>1e-4
    if not saved:OUT.write_text(json.dumps(r,indent=2)+'\n')
