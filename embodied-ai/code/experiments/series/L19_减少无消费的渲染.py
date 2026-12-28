"""Frozen-command A/B tests for the course's LIBERO loop. No implicit reset between blocks."""
from time import perf_counter
from pathlib import Path
import json
import sys
import random
import functools
import numpy as np
from rig import ROOT,task_env,pack
from L12_八次真实采样 import hash_array

OUT=ROOT/'results/series/render'
OUT.mkdir(exist_ok=True)
DATA=ROOT/'results/series/libero'
CAMERAS=('agentview_image','robot0_eye_in_hand_image')


def enable(env,name,value):
    env.env.modify_observable(name,'enabled',value)


class ImageGate:
    """Keep the Observable clock running. Only the last two commands may request RGB.
    No one is allowed to consume the skipped arrays. No wrist image in this experiment.
    """
    def __init__(self,env):
        self.obs=env.env._observables[CAMERAS[0]]
        self.original=self.obs._sensor
        self.keep=True
        self.draws=0
        self.skips=0
        self.placeholder=np.zeros((256,256,3),dtype=np.uint8)
        @functools.wraps(self.original)
        def gated(cache):
            if self.keep:
                self.draws+=1
                return self.original(cache)
            self.skips+=1
            return self.placeholder
        self.obs._sensor=gated

    def close(self):
        self.obs._sensor=self.original


def case(env,member,mode,limit=0):
    ref=json.loads((DATA/f'member{member}.json').read_text())
    trace=np.load(ROOT/f'data/rlinf/probe/obs{member}.npz',allow_pickle=False)
    env.seed(7)
    env.reset()
    for name in CAMERAS:
        if not env.env._observables[name].is_enabled():enable(env,name,True)
    env.set_init_state(np.load(DATA/'initial-state.npy',allow_pickle=False))
    for _ in range(10):obs,*_=env.step([0.]*6+[-1.])
    assert hash_array(env.get_sim_state())==ref['initial'],(hash_array(env.get_sim_state()),ref['initial'])
    assert hash_array(obs['agentview_image'])==ref['image'],(hash_array(obs['agentview_image']),ref['image'])
    blocks=[]
    gate=ImageGate(env) if mode=='steady' else None
    for i,b in enumerate(ref['blocks'][:limit or None]):
        p=pack(obs,ref['task'])
        image=p['main_images'][0].numpy().astype('int16')
        delta=np.abs(image-trace['image'][i])
        err=float(np.max(np.abs(p['states'][0].numpy()-trace['states'][i])))
        eq=True
        de=0.
        t=perf_counter()
        if mode!='both':
            if i==0:enable(env,CAMERAS[1],False)
            if mode=='block':enable(env,CAMERAS[0],False)
        for k,cmd in enumerate(b['cmd']):
            if gate:gate.keep=k>=6
            if mode=='block' and k==7:enable(env,CAMERAS[0],True)
            obs,r,done,_=env.step(cmd)
            ok=bool(env.check_success())
            goal=b['feedback'][k]
            de=max(de,float(np.max(np.abs(np.array(goal['eef'])-obs['robot0_eef_pos']))))
            eq=eq and (bool(done),ok,float(r))==(goal['done'],goal['success'],goal['reward'])
            if done or ok:break
        elapsed=perf_counter()-t
        blocks.append(dict(j=i,env_s=elapsed,max_pixel_diff=int(delta.max()),mae=float(delta.mean()),
                           state_error=err,eef_error=de,events_equal=eq,m=k+1))
        assert k+1==b['m'] and eq and de<1e-7
    if gate:gate.close()
    return dict(member=member,mode=mode,blocks=blocks,seconds=sum(b['env_s'] for b in blocks),
                draws=gate.draws if gate else None,skips=gate.skips if gate else None,
                pixel=max(b['max_pixel_diff'] for b in blocks),state=max(b['state_error'] for b in blocks))


def main():
    random.seed(17)
    np.random.seed(17)
    _,idx,env=task_env()
    try:
        env.reset()
        if '--probe' in sys.argv:
            for mode in ('steady','block','main'):
                data=case(env,0,mode,3)
                (OUT/f'probe-{mode}.json').write_text(json.dumps(data,indent=2)+'\n')
                print(mode,data['pixel'],data['state'],data['seconds'],flush=True)
            return
        for i in range(8):
            for mode in (['both','steady'] if i%2==0 else ['steady','both']):
                p=OUT/f'{mode}-{i}.json'
                if p.exists():continue
                row=case(env,i,mode)
                p.write_text(json.dumps(row,indent=2)+'\n')
                print(i,mode,row['pixel'],row['state'],row['seconds'],flush=True)
                assert not row['pixel'] and row['state']<1e-6
    finally:
        env.close()


if __name__=='__main__':main()
