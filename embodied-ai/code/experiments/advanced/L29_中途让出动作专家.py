"""Two real SmolVLA requests on one device: change their execution order at a solver boundary."""
from pathlib import Path
from statistics import median
from time import perf_counter_ns as clock
from types import SimpleNamespace as NS
import json,sys,random
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments'))
OUT=ROOT/'results/advanced/L29-live.json'

def measure():
    import torch
    from smol import inputs,build,OBS_LANGUAGE_TOKENS,OBS_LANGUAGE_ATTENTION_MASK
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
    dev='npu:0'
    net=build(dev)
    m=net.model
    x=[inputs(net,dev,i) for i in (55,90)]
    noise=[torch.randn((1,50,32),generator=torch.Generator().manual_seed(140+i)).to(dev) for i in range(2)]
    n=[10,2]
    def whole(i):
        net.config.num_steps=n[i]
        return net.predict_action_chunk(x[i],noise=noise[i].clone())
    def begin(i):
        images,masks=net.prepare_images(x[i])
        em,pad,mask=m.embed_prefix(images,masks,x[i][OBS_LANGUAGE_TOKENS],x[i][OBS_LANGUAGE_ATTENTION_MASK],state=net.prepare_state(x[i]))
        _,kv=m.vlm_with_expert.forward(attention_mask=make_att_2d_masks(pad,mask),
                   position_ids=pad.cumsum(1)-1,past_key_values=None,inputs_embeds=[em,None],
                   use_cache=True,fill_kv_cache=True)
        return NS(pad=pad,kv=kv,state=noise[i].clone(),steps=n[i],done=0)
    def until(s,end):
        dt=-1./s.steps
        for k in range(s.done,end):
            t=torch.tensor(1.+k*dt,dtype=torch.float32,device=dev).expand(1)
            s.state=s.state+dt*m.denoise_step(s.pad,s.kv,s.state,t)
            s.done+=1
        return s.state[:,:,:7]
    def cycle(mode):
        torch.npu.synchronize()
        base=torch.npu.memory_allocated(0)
        torch.npu.reset_peak_memory_stats(0)
        start=clock()
        a=begin(0)
        until(a,3)
        torch.npu.synchronize()
        arrival=clock()
        def finish(s):
            y=until(s,s.steps)
            torch.npu.synchronize()
            return y,clock()
        if mode=='interrupt':
            y1,t1=finish(begin(1))
            y0,t0=finish(a)
        else:
            y0,t0=finish(a)
            del a
            y1,t1=finish(begin(1))
        return (y0,y1),dict(submit_ms=(arrival-start)/1e6,first_ms=(t0-start)/1e6,
           second_ms=(t1-arrival)/1e6,total_ms=(max(t0,t1)-start)/1e6,peak=torch.npu.max_memory_allocated(0)-base)
    with torch.inference_mode():
        ref=[whole(i) for i in range(2)]
        wrong=begin(0)
        until(wrong,3)
        b=begin(1)
        wrong.kv=b.kv
        wrong.pad=b.pad
        incorrect=(until(wrong,10)-ref[0]).abs().max().item()
        del wrong,b
        tests={'serial':[],'interrupt':[]}
        rng=random.Random(75)
        for rep in range(-2,9):
            keys=list(tests)
            rng.shuffle(keys)
            for k in keys:
                pred,r=cycle(k)
                r['errors']=[(a-ref[j]).abs().max().item() for j,a in enumerate(pred)]
                if rep>=0:tests[k].append(r)
                del pred
        return dict(device=torch.npu.get_device_name(0),steps=n,split=3,stale=incorrect,tests=tests)

def check(d):
    assert d['steps']==[10,2] and d['stale']>1e-4
    print('wrong KV',d['stale'])
    for name,t in d['tests'].items():
        print(name,{k:median(s[k] for s in t) for k in t[0] if k!='errors'},'max',max(max(r['errors']) for r in t))
        assert len(t)==9 and max(max(r['errors']) for r in t)<1e-4
        for r in t:
            assert abs(max(r['submit_ms']+r['second_ms'],r['first_ms'])-r['total_ms'])<1e-5

if __name__=='__main__':
    frozen='--records' in sys.argv
    r=json.loads(OUT.read_text()) if frozen else measure()
    check(r)
    if not frozen:OUT.write_text(json.dumps(r,indent=2)+'\n')
