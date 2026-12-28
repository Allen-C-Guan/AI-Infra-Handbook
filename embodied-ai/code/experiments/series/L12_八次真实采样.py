"""Sequential group, same restored scene, RLinf OpenVLA-OFT with LIBERO and Ascend."""
import hashlib
import json
import random
from time import perf_counter
import numpy as np
import torch
from rig import ROOT,model,pack,task_env

OUT=ROOT/'results/series/libero'
OUT.mkdir(parents=True,exist_ok=True)
OBS=ROOT/'data/rlinf/probe'
OBS.mkdir(parents=True,exist_ok=True)


def hash_array(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def run():
    from rlinf.envs.action_utils import prepare_actions_for_libero
    torch.npu.set_device(0)
    torch.manual_seed(17)
    random.seed(17)
    np.random.seed(17)
    suite,idx,env=task_env()
    name=suite.get_task(idx).language
    try:
        env.reset()
        start=env.get_sim_state().copy()
        fixed=OUT/'initial-state.npy'
        if fixed.exists():
            start=np.load(fixed,allow_pickle=False)
        else:
            np.save(fixed,start)
        net,info=model()
        assert not any(info.values()),info
        for member in range(8):
            path=OUT/f'member{member}.json'
            if path.exists() and (OBS/f'obs{member}.npz').exists():continue
            seed=701+member
            env.seed(7)
            env.reset()
            obs=env.set_init_state(start)
            for _ in range(10):obs,*_=env.step([0.]*6+[-1.])
            initial=hash_array(env.get_sim_state())
            image=hash_array(obs['agentview_image'])
            np.random.seed(seed)
            torch.manual_seed(seed)
            random.seed(seed)
            raw=[]
            token,states,main=[],[],[]
            ok=False
            clock=perf_counter()
            for j in range(32):
                inp=pack(obs,name)
                main.append(inp['main_images'][0].numpy())
                states.append(inp['states'][0].numpy())
                torch.npu.synchronize()
                t=perf_counter()
                act,rec=net.predict_action_batch(env_obs=inp,do_sample=True,temperature=1.6,top_k=-1,calculate_values=False)
                torch.npu.synchronize()
                pred=perf_counter()-t
                ctrl=prepare_actions_for_libero(act.detach().float().cpu().numpy().copy(),'openvla_oft')[0]
                ids=rec['forward_inputs']['action_tokens'].detach().cpu().numpy()[0].reshape(8,7)
                old=rec['prev_logprobs'].reshape(8,7).float().cpu().tolist()
                token.append(ids)
                feedback=[]
                t=perf_counter()
                for cmd in ctrl:
                    obs,reward,done,_=env.step(cmd.tolist())
                    ok=bool(env.check_success())
                    feedback.append(dict(done=bool(done),success=ok,reward=float(reward),eef=obs['robot0_eef_pos'].tolist()))
                    if done or ok:break
                raw.append(dict(j=j,pred_s=pred,env_s=perf_counter()-t,m=len(feedback),ids=ids.tolist(),
                                old=old,cmd=ctrl.tolist(),feedback=feedback))
                if done or ok:break
            elapsed=perf_counter()-clock
            np.savez_compressed(OBS/f'obs{member}.npz',image=np.stack(main),states=np.stack(states),tokens=np.stack(token))
            n=sum(x['m'] for x in raw)
            row=dict(version=0,member=member,seed=seed,task=name,idx=idx,
                     initial=initial,image=image,success=ok,steps=n,elapsed_s=elapsed,blocks=raw)
            path.write_text(json.dumps(row,indent=1)+'\n')
            print(member,ok,n,len(raw),round(elapsed,3),image[:10],initial[:10],flush=True)
    finally:
        env.close()


if __name__=='__main__':
    run()
