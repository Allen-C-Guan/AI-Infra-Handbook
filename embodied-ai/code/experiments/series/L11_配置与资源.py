"""Hydra composition and layout checks. Does not start a Ray cluster."""
from pathlib import Path
import json
import hashlib
import os
import sys

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/series/L11.json'
FIELDS=['runner.task_type','cluster.num_nodes','cluster.component_placement',
'env.train.total_num_envs','env.train.group_size','env.train.rollout_epoch',
'env.train.auto_reset','env.train.ignore_terminations','env.train.max_episode_steps',
'env.train.max_steps_per_rollout_epoch','env.train.reward_coef','env.eval.auto_reset',
'env.eval.total_num_envs','actor.model.model_type','actor.model.implement_version',
'actor.model.num_action_chunks','actor.model.action_dim','actor.model.num_images_in_input',
'actor.model.unnorm_key','actor.model.use_proprio','actor.model.precision',
'actor.model.max_prompt_length','actor.training_backend','actor.micro_batch_size',
'actor.global_batch_size','actor.enable_offload','actor.fsdp_config.strategy',
'algorithm.adv_type','algorithm.loss_type','algorithm.loss_agg_func','algorithm.group_size',
'algorithm.reward_type','algorithm.logprob_type','algorithm.normalize_advantages',
'algorithm.clip_ratio_low','algorithm.clip_ratio_high','algorithm.filter_rewards',
'algorithm.rewards_lower_bound','algorithm.rewards_upper_bound','algorithm.kl_beta',
'rollout.rollout_backend','rollout.sampling_params.temperature_train','rollout.sampling_params.top_k',
'rollout.pipeline_stage_num','rollout.enable_offload','weight_syncer.type','reward.use_reward_model']


def quantity(d,env_ranks=8,actor_ranks=8):
    total,g,stage=[d[k] for k in ('env.train.total_num_envs','env.train.group_size','rollout.pipeline_stage_num')]
    horizon=d['env.train.max_steps_per_rollout_epoch']
    h=d['actor.model.num_action_chunks']
    glob=d['actor.global_batch_size']
    micro=d['actor.micro_batch_size']
    if min(total,g,stage,horizon,h,env_ranks,actor_ranks,glob,micro)<1:
        raise ValueError("nonpositive")
    if total%(env_ranks*stage*g):
        raise ValueError("group")
    if horizon%h:
        raise ValueError("horizon")
    if glob%(micro*actor_ranks):
        raise ValueError("micro")
    return dict(env_per_stage=total//(env_ranks*stage),
                groups_per_stage=total//(env_ranks*stage*g),chunks_per_slot=horizon//h,
                planned_env_slots=total*horizon*d['env.train.rollout_epoch'],
                accum=glob//(micro*actor_ranks))


def run():
    import rlinf
    from hydra import initialize_config_dir,compose
    from omegaconf import OmegaConf
    from rlinf.envs.layout import EnvLayout
    from rlinf.config import resolve_env_mode_cfg,validate_env_training_cfg
    from rlinf.workers.rollout.utils import get_rollout_backend_worker
    path=Path(os.environ['EMBODIED_PATH'])/'config'
    def extract(cfg):
        parsed=OmegaConf.to_container(cfg,resolve=True)
        d={}
        for key in FIELDS:
            data=parsed
            for k in key.split('.'):data=data[k]
            d[key]=data
        return d
    with initialize_config_dir(version_base='1.1',config_dir=str(path)):
        def load(overrides):
            return compose(config_name='libero_spatial_grpo_openvlaoft',overrides=overrides)
        cfg=load([])
        base=extract(cfg)
        override=extract(load(['algorithm.group_size=4','rollout.pipeline_stage_num=2']))
        other=extract(load(['algorithm.logprob_type=chunk_level']))
        files=['libero_spatial_grpo_openvlaoft.yaml','base/embodied_rl.yaml',
               'algorithm/grpo.yaml','model/openvla_oft.yaml','env/libero_spatial.yaml',
               'cluster/collocated.yaml','weight_syncer/patch_syncer.yaml','hybrid_engines/fsdp.yaml']
        digest={k:hashlib.sha256((path/k).read_bytes()).hexdigest() for k in files}
        resolve_env_mode_cfg(cfg.env.train,'env.train',8)
        layout=EnvLayout(cfg.env.train,8,'env.train')
        validate_env_training_cfg(cfg,layout,stage_num=1,actor_world_size=8)
        cls=get_rollout_backend_worker(cfg)
        return dict(commit=os.environ['RLINF_REVISION'],config_sha256=digest,base=base,
            rollout_class=cls.__module__+'.'+cls.__name__,
            changed_layout={k:v for k,v in override.items() if base[k]!=v},
            changed_loss={k:v for k,v in other.items() if base[k]!=v},
            verified_layout='eight env workers, stage=1, eight actors')


def checks(d):
    base=d['base']
    x=quantity(base)
    assert x==dict(env_per_stage=8,groups_per_stage=1,chunks_per_slot=64,planned_env_slots=524288,accum=64)
    different=quantity({**base,**d['changed_layout']})
    assert different['groups_per_stage']==1 and different['env_per_stage']==4
    for key,wrong,reason in [('rollout.pipeline_stage_num',2,'group'),
                             ('env.train.max_steps_per_rollout_epoch',510,'horizon'),
                             ('actor.global_batch_size',16383,'micro')]:
        try:quantity({**base,key:wrong})
        except ValueError as e:
            assert str(e)==reason
        else:raise AssertionError(key)
    assert d['changed_loss']=={'algorithm.logprob_type':'chunk_level'}
    return x


if __name__=='__main__':
    records='--records' in sys.argv
    result=json.loads(OUT.read_text()) if records else run()
    result['arithmetic']=checks(result)
    if not records:OUT.write_text(json.dumps(result,indent=2)+'\n')
    print(result['rollout_class'],result['arithmetic'],result['changed_layout'])
