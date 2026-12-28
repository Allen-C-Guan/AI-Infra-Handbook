"""Real first OFT layer. Also controlled rectangular sweeps; no weights needed for replay."""
from pathlib import Path
import sys,json,time,statistics,math,random
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/series'))
S=ROOT/'results/advanced'
P=S/'L41.json'
def capture(torch):
    import numpy as np
    from rig import model
    net,report=model()
    assert not any(report.values())
    task=json.loads((ROOT/'results/series/libero/member0.json').read_text())['task']
    with np.load(ROOT/'data/rlinf/probe/obs0.npz') as obs:
        x=dict(task_descriptions=[task],states=torch.from_numpy(obs['states'][:1]),main_images=torch.from_numpy(obs['image'][:1]))
    orig=torch.nn.functional.scaled_dot_product_attention
    raw=[]
    def tap(q,k,v,*args,**kw):
        if q.shape[-2:]==(440,128):
            if not raw:raw.append((q,k,v,kw['attn_mask']))
            else:raw.append(None)
        return orig(q,k,v,*args,**kw)
    torch.nn.functional.scaled_dot_product_attention=tap
    try:
        with torch.no_grad():
            net.predict_action_batch(env_obs=x,do_sample=True,temperature=1.6,top_k=-1,calculate_values=False)
        torch.npu.synchronize()
    finally:torch.nn.functional.scaled_dot_product_attention=orig
    assert len(raw)==32
    return raw[0]
def run():
    import torch,torch_npu
    from torch.nn import functional as F
    torch.npu.set_device(0)
    torch.manual_seed(3141)
    data=capture(torch)
    rng=random.Random(3141)
    def one(name,q,k,v,mask):
        xs=[z.detach().requires_grad_() for z in (q,k,v)]
        grad=torch.randn_like(q)
        m=(mask<0).contiguous()
        assert not m.all(-1).any()
        assert bool(((mask==0)|(mask==torch.finfo(mask.dtype).min)|(mask==-torch.inf)).all())
        print(name,q.shape,mask.shape,mask.stride(),mask.min().item(),m.sum().item(),flush=True)
        def base():return F.scaled_dot_product_attention(*xs,attn_mask=mask,dropout_p=0.,is_causal=False)
        def fused():
            return torch_npu.npu_fusion_attention(*xs,q.shape[1],'BNSD',atten_mask=m,scale=q.shape[-1]**-0.5,
                                                 sparse_mode=1,keep_prob=1.)[0]
        def forward(f):
            with torch.no_grad():return f()
        def both(f):
            y=f()
            return y,*torch.autograd.grad(y,xs,grad)
        def cpu():
            z=[t.detach().cpu().double().requires_grad_() for t in xs]
            dots=(z[0]@z[1].transpose(-1,-2))*q.shape[-1]**-0.5
            y=dots.masked_fill(m.cpu(),-torch.inf).softmax(-1)@z[2]
            return [t.detach() for t in [y,*torch.autograd.grad(y,z,grad.cpu().double())]]
        ref=cpu()
        rec=dict(name=name,shape=[list(t.shape) for t in [q,k,v,mask]],stride=[list(t.stride()) for t in [q,k,v,mask]],
                 mask_min=mask.min().item(),blocked=m.sum().item(),valid_per_row=[int(v) for v in (~m).sum(-1)[0,0].cpu().tolist()],
                 dtype=str(q.dtype),mask_dtype=str(mask.dtype),tests={})
        for label,f in [('sdpa',base),('fused',fused)]:
            out=both(f)
            errors=[]
            for a,b in zip(out,ref):
                diff=a.detach().cpu().double()-b
                errors.append([diff.abs().max().item(),diff.norm().item()/max(1e-10,b.norm().item())])
            print(label,errors,flush=True)
            del out
            rec['tests'][label]=dict(errors=errors)
        for which,call in [('infer',forward),('train',both)]:
            inner=12 if which=='infer' else 5
            choices=[('sdpa',base),('fused',fused)]
            for label,f in choices:
                for _ in range(4):call(f)
                torch.npu.synchronize()
                torch.npu.reset_peak_memory_stats()
                start=torch.npu.memory_allocated()
                out=call(f)
                torch.npu.synchronize()
                peak=torch.npu.max_memory_allocated()-start
                rec['tests'][label][which]=dict(peak=peak,times_us=[])
                del out
            for r in range(7):
                rng.shuffle(choices)
                for label,f in choices:
                    torch.npu.synchronize()
                    start=time.perf_counter_ns()
                    for _ in range(inner):call(f)
                    torch.npu.synchronize()
                    rec['tests'][label][which]['times_us'].append((time.perf_counter_ns()-start)/1e3/inner)
        return rec
    samples=[one('OFT',*data)]
    for nq,nk in [(50,177),(50,2048),(1,2048),(177,177)]:
        q,k,v=[torch.randn((1,15,t,64),device='npu',dtype=torch.bfloat16) for t in (nq,nk,nk)]
        mask=torch.zeros(1,1,nq,nk,device='npu',dtype=q.dtype)
        mask[:,:,:,-9:]=torch.finfo(q.dtype).min
        samples.append(one('controlled',q,k,v,mask))
    return dict(device=torch.npu.get_device_name(0),ext=torch_npu.__version__,cases=samples)
def check(d):
    for r in d['cases']:
        print(r['shape'][0],r['shape'][1],r['stride'],min(r['valid_per_row']),r['blocked'])
        assert r['blocked']==sum(r['shape'][1][2]-v for v in r['valid_per_row'])
        for key,s in r['tests'].items():
            print(key,*(f"{statistics.median(s[i]['times_us']):.2f} us {s[i]['peak']/2**20:.3f} MiB" for i in ('infer','train')),
                  [round(e[1],5) for e in s['errors']])
            assert all(math.isfinite(a) and math.isfinite(b) for a,b in s['errors'])
            assert all(len(s[i]['times_us'])==7 and s[i]['peak']>0 for i in ('infer','train'))
if __name__=='__main__':
    saved='--records' in sys.argv
    d=json.loads(P.read_text()) if saved else run()
    check(d)
    if not saved:P.write_text(json.dumps(d,indent=2)+'\n')
