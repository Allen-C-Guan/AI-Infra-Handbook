"""OFT end-to-end trial. Isolated one-process, one-call-at-a-time interception; no framework edits."""
import json,sys,statistics,hashlib,time,random,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/series'))
P=ROOT/'results/advanced'/('L49-repeat.json' if '--repeat' in sys.argv else 'L49.json')
MODES=('original','explicit','fused','hoist')
def keylist():
    return [(i,j) for i in range(8) for j in range(12 if i<7 else 11)]
def run():
    import torch,torch_npu,numpy as np
    from rig import model
    from torch.nn import functional as F
    device='npu:0'
    torch.npu.set_device(device)
    torch.manual_seed(3149)
    rng=random.Random(4149 if '--repeat' in sys.argv else 3149)
    net,report=model()
    assert not any(report.values()) and net.vocab_size-net.config.n_action_bins==31744
    task=json.loads((ROOT/'results/series/libero/member0.json').read_text())['task']
    pool={}
    for i in range(8):
        with np.load(ROOT/f'data/rlinf/probe/obs{i}.npz') as a:
            for j in range(len(a['tokens'])):
                pool[i,j]=(dict(task_descriptions=[task],states=torch.from_numpy(a['states'][j:j+1].copy()),
                        main_images=torch.from_numpy(a['image'][j:j+1].copy())),
                        torch.from_numpy(a['tokens'][j].reshape(1,56).copy()).long()-31744)
    assert list(pool)==keylist()
    original=F.scaled_dot_product_attention
    mode='original'
    seen=[]
    tracker=None
    debug=None
    def explicit(q,k,v,mask):
        c=q.shape[-1]**(-0.25)
        prob=((q.float()*c)@(k.transpose(-2,-1).float()*c)+mask.float()).softmax(-1)
        return (prob@v.float()).to(q.dtype)
    def candidate(q,k,v,mask):
        return torch_npu.npu_fusion_attention(q,k,v,32,'BNSD',atten_mask=mask,scale=128**-.5,sparse_mode=1,keep_prob=1.)[0]
    def dispatch(q,k,v,*args,**kw):
        nonlocal tracker
        if q.shape[1:]!=(32,440,128):
            return original(q,k,v,*args,**kw)
        mask=kw.get('attn_mask')
        if args or q.shape[0]!=1 or any(t.dtype!=torch.bfloat16 or t.shape!=q.shape for t in (q,k,v)) or mask is None or mask.shape!=(1,1,440,440) or mask.stride(2)!=0 or kw.get('dropout_p')!=0. or kw.get('is_causal')!=False:
            return original(q,k,v,*args,**kw)
        # Only this frozen OFT code path with verified mask semantics may enter.
        if debug is not None:
            debug.append(mask[0,0,0].detach())
        seen.append(1)
        if mode=='explicit':
            return explicit(q,k,v,mask)
        if mode=='fused':return candidate(q,k,v,(mask<0).contiguous())
        if mode=='hoist':
            if tracker is None:tracker=(mask<0).contiguous()
            return candidate(q,k,v,tracker)
        return original(q,k,v,*args,**kw)
    pred=[]
    def record(m,args,out):
        pred.append(out.logits[:,383:439,31744:32000].detach().clone())
    def once(k,m,sample):
        nonlocal mode,tracker
        mode=m
        seen.clear()
        tracker=None
        F.scaled_dot_product_attention=original if m=='original' else dispatch
        try:
            out=net.predict_action_batch(env_obs=pool[k][0],do_sample=sample,temperature=1.6,top_k=-1,calculate_values=False)
        finally:F.scaled_dot_product_attention=original
        if m!='original':assert len(seen)==32,len(seen)
        return out
    def timed(k,m,mem=False):
        torch.npu.synchronize()
        if mem:
            torch.npu.reset_peak_memory_stats()
            start=torch.npu.memory_allocated()
        t=time.perf_counter_ns()
        out=once(k,m,True)
        torch.npu.synchronize()
        elapsed=(time.perf_counter_ns()-t)/1.e6
        return dict(ms=elapsed,delta=torch.npu.max_memory_allocated()-start if mem else None)
    with torch.inference_mode():
        first={m:timed((0,0),m) for m in MODES}
        print('first',first,flush=True)
        for _ in range(2):
            for m in MODES:once((0,0),m,True)
        tracker=None
        memory={}
        for m in MODES:
            tracker=None
            memory[m]=timed((0,0),m,True)['delta']
        hook=net.language_model.register_forward_hook(record)
        scores=[]
        for key in keylist():
            def predict(m):
                nonlocal debug
                debug=[] if m=='hoist' else None
                action,out=once(key,m,False)
                token=out['forward_inputs']['action_tokens'].reshape(1,56).long().cpu()-31744
                raw=pred.pop().cpu().float()
                assert torch.equal(raw.argmax(-1),token)
                if debug is not None:
                    stack=torch.stack(debug).cpu()
                    assert torch.all(stack==stack[0]) and bool((stack[0]==0).any())
                    assert torch.all((stack==0)|(stack==torch.finfo(stack.dtype).min))
                    debug=None
                lp=(raw/1.6).log_softmax(-1)
                return token,action.cpu().float(),lp
            ref,act,baseline=predict('original')
            fixed=pool[key][1]
            gap=baseline.topk(2).values
            row=dict(key=list(key),margin=(gap[...,0]-gap[...,1]).min().item(),modes={})
            for m in MODES[1:]:
                tok,y,lp=predict(m)
                e=(lp-baseline).gather(2,fixed[...,None])
                row['modes'][m]=dict(flip=(tok!=ref).sum().item(),action=(y-act).abs().max().item(),
                    logp=e.abs().max().item(),sum=e.sum().item(),tv=((lp.exp()-baseline.exp()).abs().sum(-1)*.5).max().item())
            scores.append(row)
            if key[1]==0:print(key,row,flush=True)
        hook.remove()
        trials=[]
        for split in ('dev','hold'):
            keys=[k for k in keylist() if (k[0]<4)==(split=='dev')]
            for rep in range(2):
                order=keys.copy()
                rng.shuffle(order)
                for k in order:
                    plans=list(MODES)
                    rng.shuffle(plans)
                    for m in plans:trials.append([split,*k,rep,m,timed(k,m)['ms']])
    return dict(device=torch.npu.get_device_name(0),ext=str(torch_npu.__version__),first=first,memory=memory,scores=scores,trials=trials)
def report(d):
    assert len(d['scores'])==95 and len(d['trials'])==760
    print('first',d['first'],'bytes',d['memory'])
    for k in ('dev','hold'):
        for m in MODES:
            ts=[row[-1] for row in d['trials'] if row[0]==k and row[-2]==m]
            print(k,m,len(ts),round(statistics.median(ts),3),round(sorted(ts)[math.ceil(.95*len(ts))-1],3),end=' ')
            if m=='original':print();continue
            rows=[r['modes'][m] for r in d['scores'] if (r['key'][0]<4)==(k=='dev')]
            print(sum(v['flip'] for v in rows),sum(v['flip']>0 for v in rows),
                *[round(max(abs(v[field]) for v in rows),6) for field in ('action','logp','sum','tv')])
            assert len(ts)==2*len(rows)
if __name__=='__main__':
    saved='--records' in sys.argv
    data=json.loads(P.read_text()) if saved else run()
    report(data)
    if not saved:P.write_text(json.dumps(data,indent=2)+'\n')
    elif '--repeat' not in sys.argv:report(json.loads(P.with_name('L49-repeat.json').read_text()))
