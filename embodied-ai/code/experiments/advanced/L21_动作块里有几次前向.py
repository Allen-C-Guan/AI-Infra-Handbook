"""Two different software environments. See --smol / --oft. --records imports no torch."""
import sys, json, random, math
from pathlib import Path
from statistics import median
from time import perf_counter
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/advanced'
sys.path[0:0]=[str(ROOT/'experiments'),str(ROOT/'experiments/series')]

def tap(module,key,out):
    def capture(m,args,kw,y):
        def shape(x):return list(x.shape) if hasattr(x,'shape') else None
        def record(x):
            if hasattr(x,'logits'):return x.logits
            if hasattr(x,'last_hidden_state'):return x.last_hidden_state
            return x
        out.setdefault(key,[]).append(dict(inputs=[shape(x) for x in args],
            kwargs={k:shape(x) for k,x in kw.items() if shape(x)},output=shape(record(y))))
    return module.register_forward_hook(capture,with_kwargs=True)

def smol(torch):
    from smol import build,inputs
    net=build('npu:0')
    x=inputs(net,'npu:0')
    torch.manual_seed(1011)
    z=torch.randn((1,net.config.chunk_size,net.config.max_action_dim),device='cpu').to('npu:0')
    def call(k):
        net.config.num_steps=k
        return net.predict_action_chunk(x,noise=z.clone()).clone()
    events={}
    m=net.model
    vlm=m.vlm_with_expert.get_vlm_model()
    handles=[tap(layer,name,events) for name,layer in [('vision',vlm.vision_model),('connector',vlm.connector),
        ('state',m.state_proj),('input',m.action_in_proj),('output',m.action_out_proj)]]
    # Upstream calls .forward() directly. Module hooks on the parent would miss this boundary.
    original=m.vlm_with_expert.forward
    def capture(*args,**kw):
        events.setdefault('transformer',[]).append(dict(fill=kw['fill_kv_cache'],
            positions=list(kw['position_ids'].shape),mask=list(kw['attention_mask'].shape),
            embeddings=[None if x is None else list(x.shape) for x in kw['inputs_embeds']]))
        return original(*args,**kw)
    m.vlm_with_expert.forward=capture
    base=call(10)
    del m.vlm_with_expert.forward
    for h in handles:h.remove()
    dev='npu:0'
    tests={}
    for k in (2,4,10):
        for _ in range(2):cur=call(k)
        test=(cur-base).abs()
        tests[str(k)]=dict(mae=test.mean().item(),max=test.max().item(),ms=[])
    rs=random.Random(42)
    for rep in range(9):
        order=[2,4,10]
        rs.shuffle(order)
        for k in order:
            torch.npu.synchronize()
            begin=perf_counter()
            value=call(k)
            torch.npu.synchronize()
            tests[str(k)]['ms'].append((perf_counter()-begin)*1000)
    for row in tests.values():row['median_ms']=median(row['ms'])
    return dict(device=torch.npu.get_device_name(0),model='SmolVLA',events=events,configured_use=net.config.n_action_steps,
                shape=list(base.shape),noise=list(z.shape),tests=tests)

def oft(torch):
    import numpy as np
    from rig import model
    net,info=model()
    assert not any(info.values())
    sample=json.loads((ROOT/'results/series/libero/member0.json').read_text())
    with np.load(ROOT/'data/rlinf/probe/obs0.npz') as d:
        x=dict(main_images=torch.from_numpy(d['image'][:1]),task_descriptions=[sample['task']],states=torch.from_numpy(d['states'][:1]))
    out={}
    handles=[tap(layer,name,out) for name,layer in [('vision',net.vision_backbone),
        ('projection',net.projector),('language',net.language_model),('lm_head',net.language_model.lm_head)]]
    def call():
        torch.manual_seed(701)
        return net.predict_action_batch(env_obs=x,do_sample=True,temperature=1.6,top_k=-1,calculate_values=False)
    a,r=call()
    for h in handles:h.remove()
    b,t=call()
    ids=r['forward_inputs']['action_tokens']
    return dict(device=torch.npu.get_device_name(0),model='OpenVLA-OFT',events=out,shape=list(a.shape),
        fields={k:list(x.shape) for k,x in r['forward_inputs'].items() if hasattr(x,'shape')},
        n=ids.numel(),same=bool(torch.equal(a,b) and torch.equal(ids,t['forward_inputs']['action_tokens'])),
        matches_archive=ids.cpu().reshape(8,7).tolist()==sample['blocks'][0]['ids'])

def verify(case,r):
    cnt={k:len(v) for k,v in r['events'].items()}
    if case=='smol':
        assert [cnt[k] for k in ['vision','connector','state','input','output','transformer']]==[2,2,1,10,10,11]
        assert [a['fill'] for a in r['events']['transformer']]==[True]+[False]*10
        assert r['shape']==[1,50,7] and r['noise']==[1,50,32]
        for k,test in r['tests'].items():
            assert len(test['ms'])==9 and all(t>0 for t in test['ms'])
            assert test['median_ms']==median(test['ms']) and math.isfinite(test['max'])
        assert r['tests']['10']['max']==0 and r['tests']['2']['mae']>0
    else:
        assert all(cnt.get(k)==1 for k in ['vision','projection','language','lm_head'])
        assert r['same'] and r['shape']==[1,8,7] and r['n']==56
    print(case,cnt,r['shape'])

if __name__=='__main__':
    for name,fn in [('smol',smol),('oft',oft)]:
        target=OUT/f'L21-{name}.json'
        if '--records' in sys.argv:verify(name,json.loads(target.read_text()))
        elif '--'+name in sys.argv:
            import torch,torch_npu
            torch.npu.set_device(0)
            with torch.inference_mode():result=fn(torch)
            print(json.dumps(result)[-540:])
            verify(name,result)
            target.write_text(json.dumps(result,indent=2)+'\n')
    if not any(x in sys.argv for x in ('--records','--smol','--oft')):raise SystemExit('use --records, --smol or --oft')
