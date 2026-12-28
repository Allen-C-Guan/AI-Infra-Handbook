"""Static vs rebuilt masks. Direct RLinf predicate and SDPA, no global monkey patch."""
import json,random,sys
from statistics import median
from pathlib import Path
from time import perf_counter
OUT=Path(__file__).resolve().parents[2]/'results/series/L19-mask.json'


def measure(device):
    import torch
    from torch.nn.functional import scaled_dot_product_attention as attention
    from rlinf.scheduler.hardware.accelerators.ascend_npu import boolean_attention_mask as convert
    dtype=torch.bfloat16
    cases={}
    for name,x in [('prefix',[0.,-float('inf')]),('bias',[0.,-.5]),
                   ('finite',[torch.finfo(dtype).min]*2),('hidden',[-float('inf')]*2)]:
        a=torch.tensor([x],device=device,dtype=dtype)
        y=convert(a)
        cases[name]=None if y is None else y.cpu().tolist()
        if name=='prefix':
            a[0,1]=-.5
            cases['modified']=convert(a) is None
    torch.manual_seed(2620)
    q,k,v=[torch.randn((1,8,512,64),dtype=dtype).to(device) for _ in range(3)]
    mask=torch.full((512,512),-float('inf'),device=device,dtype=dtype).triu(1)
    boolean=convert(mask)
    assert boolean is not None
    def call(mode):
        m=mask
        if mode=='bool':m=boolean
        if mode=='check':m=convert(mask,use_cache=False)
        if mode=='hit':m=convert(mask)
        return attention(q,k,v,attn_mask=m,dropout_p=0.)
    ref=call('add').float()
    b=call('bool').float()
    errors=(ref-b).abs()
    r=dict(cases=cases,shape=list(q.shape),dtype=str(dtype),
           max=errors.max().item(),mae=errors.mean().item(),
           rms_ratio=(errors.square().mean()/ref.square().mean()).sqrt().item())
    if device.startswith('npu'):
        def sync():torch.npu.synchronize()
        modes=['add','bool','check','hit']
        g=random.Random(23)
        samples={m:[] for m in modes}
        for m in modes:
            for _ in range(10):call(m)
        for _ in range(21):
            g.shuffle(modes)
            for m in modes:
                sync()
                t=perf_counter()
                for _ in range(20):call(m)
                sync()
                samples[m].append((perf_counter()-t)*1e6/20)
        r.update(us=samples,median_us={m:median(a) for m,a in samples.items()})
    return r


if __name__=='__main__':
    saved='--records' in sys.argv
    r=json.loads(OUT.read_text()) if saved else {d:measure(d) for d in (['cpu','npu:0'] if '--npu' in sys.argv else ['cpu'])}
    for d,a in r.items():
        assert a['cases']==dict(prefix=[[True,False]],modified=True,bias=None,finite=None,hidden=[[False,False]])
        assert a['rms_ratio']<.02 and a['max']<.1
        for m,samples in a.get('us',{}).items():
            assert len(samples)==21 and min(samples)>0 and median(samples)==a['median_us'][m]
        print(d,{k:v for k,v in a.items() if k!='us'})
    if not saved:OUT.write_text(json.dumps(r,indent=2)+'\n')
