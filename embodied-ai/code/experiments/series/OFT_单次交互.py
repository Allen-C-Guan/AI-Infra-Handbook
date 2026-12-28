"""One real task burst on the public model. Not a benchmark success-rate run."""
import json
import time
import random
import torch
import numpy as np
from rig import ROOT,model,pack,reset,task_env


def sync():
    torch.npu.synchronize()


def as_list(x):
    return x.detach().cpu().tolist()


def main():
    from rlinf.envs.action_utils import prepare_actions_for_libero
    random.seed(17)
    torch.manual_seed(17)
    np.random.seed(17)
    torch.npu.set_device(0)
    suite,idx,env=task_env()
    instruction=suite.get_task(idx).language
    try:
        obs=reset(env)
        inputs=pack(obs,instruction)
        net,report=model()
        print('load',report,flush=True)
        assert not report['missing_keys'] and not report['unexpected_keys']
        runs=[]
        with torch.no_grad():
            for i in range(3):
                sync()
                t0=time.perf_counter()
                actions,record=net.predict_action_batch(env_obs=inputs,do_sample=True,
                    temperature=1.6,top_k=-1,calculate_values=False)
                sync()
                t1=time.perf_counter()
                feed=record['forward_inputs']
                old=record['prev_logprobs'].reshape(1,8,7)
                saved={k:v.clone() for k,v in feed.items() if isinstance(v,torch.Tensor)}
                result=net.default_forward(forward_inputs=saved,compute_logprobs=True,
                                         temperature=1.6,top_k=-1,use_cache=False)
                sync()
                t2=time.perf_counter()
                new=result['logprobs'].reshape_as(old)
                diff=(new.float()-old.float()).abs()
                assert torch.isfinite(actions).all() and torch.isfinite(diff).all()
                raw=actions.detach().float().cpu().numpy().copy()
                ctrl=prepare_actions_for_libero(raw.copy(),'openvla_oft')
                row=dict(sample_s=t1-t0,rescore_s=t2-t1,inputs={k:list(v.shape) for k,v in feed.items() if isinstance(v,torch.Tensor)},
                    tokens=as_list(feed['action_tokens']),actions=raw.tolist(),commands=ctrl.tolist(),
                    prev=as_list(old.float()),now=as_list(new.float()),max_err=diff.max().item(),
                    mean_err=diff.mean().item(),before=obs['robot0_eef_pos'].tolist(),feedback=[])
                for a in ctrl[0]:
                    obs,reward,done,info=env.step(a.tolist())
                    row['feedback'].append(dict(x=obs['robot0_eef_pos'].tolist(),reward=float(reward),done=bool(done)))
                    if done:break
                inputs=pack(obs,instruction)
                runs.append(row)
                print('step',i,row['inputs'],row['max_err'],row['mean_err'],row['sample_s'],row['rescore_s'],flush=True)
                if done:break
        data=dict(model='OpenVLA-OFT RLinf',weights='39e5240e879c80b6cda6b3a83763dad717f5c05d',precision='bfloat16',
                  seed=17,device=torch.npu.get_device_name(0),task=instruction,task_idx=idx,load=report,
                  parameters=sum(p.numel() for p in net.parameters()),samples=runs)
        (ROOT/'results/series/oft-loop.json').write_text(json.dumps(data,indent=2)+'\n')
    finally:
        env.close()


if __name__=='__main__':
    main()
