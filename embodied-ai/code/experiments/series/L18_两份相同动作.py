"""An adapter test, with synthetic endpoints. No SGLang service or Cosmos model is run."""
import json,sys
from pathlib import Path
OUT=Path(__file__).resolve().parents[2]/'results/series/L18-adapter.json'


def test():
    from rlinf.models.embodiment.cosmos3.sglang_adapter import Cosmos3SGLangAdapter, shifted_timesteps
    from omegaconf import OmegaConf
    from safetensors.torch import save
    import torch
    adapter=Cosmos3SGLangAdapter(OmegaConf.create({'env':{},'rollout':{'model':{'size':'320x192'}}}),0)
    state=dict(images=torch.zeros(2,1),prompts=['test','test'],nft_noise_seed=66)
    times=shifted_timesteps(30,10.,torch.device('cpu'))
    def pack(t):
        return {'__tensor__':True,'data':save({'t':t.contiguous()})}
    def response(scale):
        a=torch.zeros(16,10)
        a[:,3]=scale
        a[:,7]=1.
        return dict(generated_output=pack(a),dit_trajectory=dict(
            latents=pack(torch.zeros(1,20)),sigmas=pack(times),timesteps=pack(times[-1:]*1000)))
    def decode(rows):
        return adapter._decode_rollout_response(rows,state)
    rows=[response(1.),response(.5)]
    act,info=decode(rows)
    raw=info['forward_inputs']['nft_x0']
    failures={}
    for key in ['times','missing','finite']:
        a=response(1.)
        if key=='times':a['dit_trajectory']['sigmas']=pack(times+.01)
        if key=='missing':del a['dit_trajectory']
        if key=='finite':a['dit_trajectory']['latents']=pack(torch.full((1,20),torch.nan))
        try:decode([a,rows[1]])
        except ValueError as e:failures[key]=str(e)
    return dict(shape=list(act.shape),raw=list(raw.shape),env_diff=(act[0]-act[1]).abs().max().item(),
        raw_diff=(raw[0]-raw[1]).abs().max().item(),prev_nonzero=int(info['prev_logprobs'].count_nonzero()),
        failures=failures)


if __name__=='__main__':
    frozen='--records' in sys.argv
    r=json.loads(OUT.read_text()) if frozen else test()
    assert r['shape']==[2,16,7] and r['raw']==[2,16,10] and r['env_diff']==r['prev_nonzero']==0
    assert r['raw_diff']==.5 and set(r['failures'])=={'times','missing','finite'}
    if not frozen:OUT.write_text(json.dumps(r,indent=2)+'\n')
    print(r)
