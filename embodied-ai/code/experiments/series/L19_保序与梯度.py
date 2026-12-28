"""Replay the controlled L13 objective with paired rows, then deliberately scramble advantages."""
from L13_真实轨迹更新对照 import extract,S,D
import random,sys,json,hashlib
OUT=S/'L19-order.json'


def run(device):
    import numpy as np
    import torch
    from rlinf.algorithms.registry import policy_loss
    ids,old,frozen,advantages,used,scores=extract(device,91)
    keys=[]
    images={}
    for i in range(8):
        with np.load(D/f'obs{i}.npz') as data:
            for j,(img,token) in enumerate(zip(data['image'],data['tokens'],strict=True)):
                assert np.array_equal(ids[len(keys)].cpu().numpy()+31744,token)
                keys.append((i,j))
                images[i,j]=img
    where={k:i for i,k in enumerate(keys)}
    arrive=keys.copy()
    random.Random(2112).shuffle(arrive)
    digest=json.loads((S/'L19-gather.json').read_text())['sha256']
    def reindex(order):
        return torch.tensor([where[k] for k in order],device=device)
    def grad(rows,wrong=False):
        b=torch.zeros(256,device=device,requires_grad=True)
        index=reindex(rows)
        adv_index=reindex(arrive) if wrong else index
        logp=(frozen[index]+b).log_softmax(-1).gather(-1,ids[index].unsqueeze(-1)).squeeze(-1)
        loss,_=policy_loss(task_type='embodied',loss_type='actor',advantages=advantages[adv_index],
            logprobs=logp,old_logprobs=old[index],loss_mask=used[index],
            reward_type='action_level',logprob_type='token_level',
            clip_ratio_low=.2,clip_ratio_high=.28,single_action_dim=7)
        loss.backward()
        return b.grad.detach(),float(loss.detach())
    g,_=grad(keys)
    a=sorted(arrive,key=where.get)
    z=[None]*len(keys)
    for key in arrive:
        assert z[where[key]] is None
        z[where[key]]=key
    errors={}
    for name,r in [('sorted',a),('slot',z),('misaligned',z)]:
        assert hashlib.sha256(np.stack([images[k] for k in r]).tobytes()).hexdigest()==digest
        p,loss=grad(r,name=='misaligned')
        errors[name]=dict(max_error=float((p-g).abs().max()),loss=loss)
    return dict(scores=scores,num=len(keys),valid=int(used.sum()),grad_norm=g.norm().item(),errors=errors)


if __name__=='__main__':
    frozen='--records' in sys.argv
    d=json.loads(OUT.read_text()) if frozen else {k:run(k) for k in (['cpu','npu:0'] if '--npu' in sys.argv else ['cpu'])}
    for item in d.values():
        e=item['errors']
        assert item['num']==95 and item['valid']==729 and item['grad_norm']>0
        assert e['sorted']['max_error']<1e-6 and e['slot']['max_error']<1e-6 and e['misaligned']['max_error']>1e-4
    if not frozen:OUT.write_text(json.dumps(d,indent=2)+'\n')
    print(d)
