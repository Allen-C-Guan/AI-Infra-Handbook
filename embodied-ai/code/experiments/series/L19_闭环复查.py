"""Put the policy back in control after the fixed-command replay, with identical seeds."""
import numpy as np
from time import perf_counter
import json
import torch
import random
from rig import ROOT,model,pack,task_env
from L19_减少无消费的渲染 import ImageGate,enable,CAMERAS
from L12_八次真实采样 import hash_array

ROOT_DATA=ROOT/'results/series/libero'
OUT=ROOT/'results/series/online'
OUT.mkdir(exist_ok=True,parents=True)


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
        start=np.load(ROOT_DATA/'initial-state.npy',allow_pickle=False)
        net,report=model()
        assert not any(report.values())
        for i in range(8):
            dest=OUT/f'member{i}.json'
            if dest.is_file():continue
            ref=json.loads((ROOT_DATA/f'member{i}.json').read_text())
            saved=np.load(ROOT/f'data/rlinf/probe/obs{i}.npz',allow_pickle=False)
            env.seed(7)
            env.reset()
            for n in CAMERAS:
                if not env.env._observables[n].is_enabled():enable(env,n,True)
            env.set_init_state(start)
            for _ in range(10):obs,*_=env.step([0.]*6+[-1.])
            assert hash_array(env.get_sim_state())==ref['initial']
            seed=701+i
            np.random.seed(seed)
            random.seed(seed)
            torch.manual_seed(seed)
            gate=ImageGate(env)
            enable(env,CAMERAS[1],False)
            frames=[]
            ok=False
            for j in range(32):
                p=pack(obs,name)
                torch.npu.synchronize()
                t=perf_counter()
                actions,record=net.predict_action_batch(env_obs=p,do_sample=True,
                            temperature=1.6,top_k=-1,calculate_values=False)
                torch.npu.synchronize()
                pt=perf_counter()-t
                ctrl=prepare_actions_for_libero(actions.detach().float().cpu().numpy().copy(),'openvla_oft')[0]
                tokens=record['forward_inputs']['action_tokens'].detach().cpu().numpy()[0].reshape(8,7)
                refb=ref['blocks'][j] if j<len(ref['blocks']) else None
                same=refb is not None and np.array_equal(tokens,saved['tokens'][j])
                obs_ok=refb is not None and np.array_equal(p['main_images'][0].numpy(),saved['image'][j])
                state_ok=refb is not None and np.array_equal(p['states'][0].numpy(),saved['states'][j])
                cmd_ok=refb is not None and np.array_equal(ctrl,np.array(refb['cmd']))
                event=[]
                t=perf_counter()
                for k,a in enumerate(ctrl):
                    gate.keep=k>=6
                    obs,r,done,_=env.step(a.tolist())
                    ok=bool(env.check_success())
                    event.append(dict(done=bool(done),success=ok,reward=float(r),eef=obs['robot0_eef_pos'].tolist()))
                    if done or ok:break
                et=perf_counter()-t
                frames.append(dict(j=j,m=len(event),pred_s=pt,env_s=et,same_tokens=same,same_image=obs_ok,
                            same_state=state_ok,same_cmd=cmd_ok,same_feedback=bool(refb and event==refb['feedback'])))
                if done or ok:break
            gate.close()
            row=dict(member=i,seed=seed,steps=sum(f['m'] for f in frames),success=ok,blocks=frames,
                     measured_s=sum(f['pred_s']+f['env_s'] for f in frames))
            dest.write_text(json.dumps(row,indent=1)+'\n')
            print(i,row['steps'],ok,row['measured_s'],sum(f['same_tokens'] for f in frames),flush=True)
    finally:env.close()


if __name__=='__main__':run()
