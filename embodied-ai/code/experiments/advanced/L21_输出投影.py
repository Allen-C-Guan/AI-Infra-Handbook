"""Replay the real linear head in isolation. This benchmark excludes transformer execution and sampling."""
from pathlib import Path
from time import perf_counter
from statistics import median
import json,random,sys
ROOT=Path(__file__).resolve().parents[2]
S=ROOT/'results/advanced/L21-head.json'

def measure():
    import torch,torch_npu,numpy as np
    sys.path.insert(0,str(ROOT/'experiments/series'))
    from rig import model
    torch.npu.set_device(0)
    net,report=model()
    assert not any(report.values())
    head=net.language_model.lm_head
    assert head.bias is None
    fixed=json.loads((ROOT/'results/series/libero/member0.json').read_text())
    with np.load(ROOT/'data/rlinf/probe/obs0.npz') as d:
        x=dict(main_images=torch.from_numpy(d['image'][:1]),task_descriptions=[fixed['task']],states=torch.from_numpy(d['states'][:1]))
    captured=[]
    def grab(mod,args,y):
        captured.append((args[0].detach(),y.detach().clone()))
    with torch.inference_mode():
        hook=head.register_forward_hook(grab)
        torch.manual_seed(701)
        net.predict_action_batch(env_obs=x,do_sample=True,temperature=1.6,top_k=-1,calculate_values=False)
        hook.remove()
        ((h,y),)=captured
        p=net.vision_backbone.get_num_patches()+127
        b=net.vocab_size-net.config.n_action_bins
        e=net.vocab_size
        target=y[:,p:p+56,b:e]
        assert (p,b,e)==(383,31744,32000)
        weights=head.weight
        rows=h[:,p:p+56,:]
        w=weights[b:e]
        ref=target.float()
        modes={'all':lambda:torch.nn.functional.linear(h,weights),
               'rows':lambda:torch.nn.functional.linear(rows,weights),
               'both':lambda:torch.nn.functional.linear(rows,w)}
        data={}
        for key,call in modes.items():
            pred=call()
            chosen=pred[:,p:p+56,:] if key=='all' else pred
            chosen=chosen[...,b:e] if key!='both' else chosen
            chosen=chosen.float()
            err=(ref-chosen).abs()
            logerr=((ref/1.6).log_softmax(-1)-(chosen/1.6).log_softmax(-1)).abs()
            data[key]=dict(shape=list(pred.shape),ms=[],max=err.max().item(),mae=err.mean().item(),
                logp_max=logerr.max().item(),mismatch=int((chosen.argmax(-1)!=ref.argmax(-1)).sum()))
            for _ in range(8):call()
        rng=random.Random(211)
        for i in range(21):
            order=list(modes)
            rng.shuffle(order)
            for k in order:
                f=modes[k]
                torch.npu.synchronize()
                t=perf_counter()
                for _ in range(20):f()
                torch.npu.synchronize()
                data[k]['ms'].append(1000*(perf_counter()-t)/20)
        for d in data.values():d['median_ms']=median(d['ms'])
    return dict(device=torch.npu.get_device_name(0),context=list(h.shape),dtype=str(h.dtype),vocabulary=[b,e],
                positions=[p,p+56],projection=data)

if __name__=='__main__':
    recorded='--records' in sys.argv
    result=json.loads(S.read_text()) if recorded else measure()
    print({k:{x:y for x,y in v.items() if x!='ms'} for k,v in result['projection'].items()})
    for k,v in result['projection'].items():
        assert len(v['ms'])==21 and min(v['ms'])>0 and median(v['ms'])==v['median_ms']
        assert v['shape']==dict(all=[1,440,32064],rows=[1,56,32064],both=[1,56,256])[k]
    if not recorded:S.write_text(json.dumps(result,indent=2)+'\n')
