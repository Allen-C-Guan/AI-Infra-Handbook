"""Helpers for the isolated LIBERO/OFT lab. No Python files from HF weights."""
from pathlib import Path
import os,json
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
WEIGHTS=ROOT/'data/rlinf/oft'


def model_preparation():
    from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
    from rlinf.models.embodiment.prismatic.processing_prismatic import (
        MultiInputPrismaticProcessor,PrismaticImageProcessor)
    from transformers import AutoTokenizer
    cfg=OpenVLAConfig.from_pretrained(str(WEIGHTS),local_files_only=True, center_crop=True)
    cfg.norm_stats.update(json.loads((WEIGHTS/'dataset_statistics.json').read_text()))
    cfg.unnorm_key='libero_spatial_no_noops'
    image=PrismaticImageProcessor.from_pretrained(str(WEIGHTS),local_files_only=True)
    tokenizer=AutoTokenizer.from_pretrained(str(WEIGHTS),padding_side='left',
                                           local_files_only=True,trust_remote_code=False)
    return cfg,MultiInputPrismaticProcessor(image_processor=image,tokenizer=tokenizer)


def task_env():
    from libero.libero import benchmark,get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    suite=benchmark.get_benchmark_dict()['libero_spatial']()
    idx=next(i for i in range(suite.n_tasks) if 'table center' in suite.get_task(i).language)
    task=suite.get_task(idx)
    bddl=Path(get_libero_path("bddl_files"))/task.problem_folder/task.bddl_file
    env=OffScreenRenderEnv(bddl_file_name=str(bddl),camera_heights=256,camera_widths=256,
            use_camera_obs=True)
    env.seed(7)
    return suite,idx,env


def reset(env):
    obs=env.reset()
    for _ in range(10):
        obs,reward,done,info=env.step([0.]*6+[-1.])
    return obs


if __name__=='__main__':
    cfg,processor=model_preparation()
    print('processor',type(processor),cfg.unnorm_key)
    suite,i,env=task_env()
    try:
        obs=reset(env)
        print(i,suite.get_task(i).language,obs['agentview_image'].shape,obs['robot0_eye_in_hand_image'].shape)
    finally:
        env.close()



def model(device='npu:0'):
    from rlinf.models.embodiment.openvla_oft.rlinf.openvla_oft_action_model import OpenVLAOFTForRLActionPrediction
    cfg,processor=model_preparation()
    cfg.use_proprio=False
    cfg.num_images_in_input=1
    cfg.use_film=False
    net,report=OpenVLAOFTForRLActionPrediction.from_pretrained(
        str(WEIGHTS),config=cfg,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,
        action_dim=7,num_action_chunks=8,add_value_head=False,max_prompt_length=128,
        output_loading_info=True,local_files_only=True)
    net.vision_backbone.set_num_images_in_input(1)
    net.setup_config_and_processor(cfg,processor)
    net.eval().to(dtype=torch.bfloat16,device=device)
    return net,report


def pack(obs,instruction):
    # Use the same per-image orientation as the standard LIBERO backend.
    from rlinf.envs.sim.libero.utils import get_libero_image
    states=np.r_[obs["robot0_eef_pos"],quat_to_axis_angle(obs["robot0_eef_quat"]),obs["robot0_gripper_qpos"]]
    return {"task_descriptions":[instruction],
            "states":torch.tensor(states[None],dtype=torch.float32),
            "main_images":torch.from_numpy(np.ascontiguousarray(get_libero_image(obs)))[None]}


def quat_to_axis_angle(q):
    q=np.asarray(q,dtype=float)
    w=float(np.clip(q[3],-1.,1.))
    s=np.sqrt(1-w*w)
    return np.zeros(3) if s<1e-10 else 2*np.arccos(w)*q[:3]/s
