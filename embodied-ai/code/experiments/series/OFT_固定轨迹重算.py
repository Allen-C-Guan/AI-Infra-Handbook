"""Re-score sampled token IDs from saved observations. Freeze all OFT weights."""
from rig import ROOT,model
import numpy as np
import torch
import json
import sys
S=ROOT/'results/series'
D=ROOT/'data/rlinf/probe'


@torch.no_grad()
def run():
    torch.npu.set_device(0)
    net,info=model()
    assert not any(info.values())
    out=[]
    for idx in range(8):
        meta=json.loads((S/f'libero/member{idx}.json').read_text())
        data=np.load(D/f'obs{idx}.npz')
        err=[]
        diffs=[]
        parts=[]
        for j,b in enumerate(meta['blocks']):
            inputs=dict(main_images=torch.from_numpy(data['image'][j:j+1]),
                        states=torch.from_numpy(data['states'][j:j+1]),task_descriptions=[meta['task']])
            # The sampling step only prepares exactly the same images and tokens.
            # Its fresh action draw is intentionally discarded.
            _,record=net.predict_action_batch(env_obs=inputs,do_sample=True,
                temperature=1.6,top_k=-1,calculate_values=False)
            feed=record['forward_inputs']
            ids=torch.tensor(b['ids'],dtype=torch.long,device='npu:0').unsqueeze(0)
            feed['action_tokens']=ids
            outs=net.default_forward(forward_inputs=dict(feed),compute_logprobs=False,
                                     compute_values=False,use_cache=False)
            logits=outs.logits[:,-57:-1,31744:32000].reshape(1,8,7,256)
            scaled=(logits/1.6).float()
            old=torch.tensor(b['old'],device='npu:0')
            new=scaled.log_softmax(-1).gather(-1,(ids-31744).unsqueeze(-1)).squeeze(-1)
            diff=(new-old).abs()
            err.append(diff.max().item())
            diffs.append(diff.mean().item())
            parts.append(scaled.cpu().numpy()[0])
            if '--probe' in sys.argv:break
        print(idx,len(parts),max(err),np.mean(diffs),flush=True)
        if '--probe' in sys.argv:break
        np.save(D/f'logit{idx}.npy',np.stack(parts))
        out.append(dict(member=idx,blocks=len(parts),max_error=max(err),mean_error=float(np.mean(diffs))))
    if '--probe' not in sys.argv:
        (S/'oft-rescore.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':run()
