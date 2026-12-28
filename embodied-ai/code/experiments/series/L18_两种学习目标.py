"""Component tests of RLinf Diffusion-NFT using the actual Edge recipe's algorithm block."""
from pathlib import Path
import os,json,sys
S=Path(__file__).resolve().parents[2]/'results/series'
OUT=S/'L18.json'


def run(device,mode):
    from omegaconf import OmegaConf
    import torch
    from rlinf.algorithms.diffusion.nft import compute_nft_loss
    cfg=OmegaConf.load(Path(os.environ["EMBODIED_PATH"])/"config/libero_spatial_nft_cosmos3_edge_sglang.yaml").algorithm
    assert cfg.adv_type=='grpo' and cfg.loss_type=='embodied_nft' and cfg.nft_target_space=='x0'
    if mode=='simple':
        cfg.nft_weight_mode='constant'
        cfg.nft_clip_ratio=None
    if mode=='clipped':
        cfg.nft_weight_mode='constant'
    v=torch.full((2,1,1),1.2,device=device,requires_grad=True)
    x=torch.ones_like(v)
    f=dict(nft_step_index=torch.tensor([1,1],device=device),
           nft_noise_level=torch.zeros(2,device=device),nft_xcur=x,
           nft_x0=x*.3,nft_v=x)
    loss,metrics=compute_nft_loss(v,f,torch.tensor([[.5],[-.5]],device=device),
                torch.ones((2,1),device=device,dtype=torch.bool),
                schedule=torch.tensor([1.,.5,0.],device=device),config=cfg)
    loss.backward()
    return dict(loss=loss.item(),gradient=v.grad.flatten().tolist(),
                pos=metrics["actor/E_pos_mean"],neg=metrics['actor/E_neg_mean'],
                clip_fraction=metrics['actor/clip_frac'])


def verify(result):
    for d,cases in result.items():
        assert abs(cases['simple']['loss']-.025)<1e-5
        assert abs(cases['clipped']['loss']-(.15**2+.3**2)*.25)<1e-5
        assert abs(cases['recipe']['loss']-(.15**2/.1+.3**2/.3)*.25)<1e-5
        for k,g in [('simple',[-.025,.075]),('clipped',[0.,.075]),('recipe',[0.,.25])]:
            assert max(abs(x-y) for x,y in zip(g,cases[k]['gradient'],strict=True))<1e-5
        print(d,cases)


if __name__=='__main__':
    frozen='--records' in sys.argv
    data=json.loads(OUT.read_text()) if frozen else {
        d:{k:run(d,k) for k in ('simple','clipped','recipe')}
        for d in (['cpu','npu:0'] if '--npu' in sys.argv else ['cpu'])}
    verify(data)
    if not frozen:OUT.write_text(json.dumps(data,indent=2)+'\n')
