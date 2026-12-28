"""Trace a fixed FP32 attention path, guard padding, and compare with pruning the common key columns."""
from pathlib import Path
from statistics import median
import sys,time,random,math,json
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/series'))
P=ROOT/'results/advanced'/('L49-compact-repeat.json' if '--repeat' in sys.argv else 'L49-compact.json')
def choose(row,shape=(1,32,440,128),drop=0,verified_model=True):
    if not verified_model or shape!=(1,32,440,128) or drop or len(row)!=440:return 'original'
    if any(x not in (0.,-3.3895313892515355e38) for x in row) or not any(x==0 for x in row):return 'original'
    return 'tested'
def run():
    import torch,torch_npu,numpy as np
    import torch.nn.functional as F
    from rig import model
    torch.npu.set_device(0)
    torch.manual_seed(4149)
    rng=random.Random(815 if '--repeat' in sys.argv else 814)
    net,_=model()
    task=json.loads((ROOT/'results/series/libero/member0.json').read_text())['task']
    cases={}
    for i in range(8):
        with np.load(ROOT/f'data/rlinf/probe/obs{i}.npz') as a:
            for j in range(len(a['tokens'])):
                cases[i,j]=(dict(task_descriptions=[task],states=torch.from_numpy(a['states'][j:j+1].copy()),
                    main_images=torch.from_numpy(a['image'][j:j+1].copy())),torch.from_numpy(a['tokens'][j].copy()).long().view(1,56)-31744)
    orig=F.scaled_dot_product_attention
    phase='survey'
    captured=[]
    counter=[]
    once_mask=None
    log=[]
    def keep(m,x,out):log.append(out.logits[:,383:439,31744:32000].detach().clone())
    def full(q,k,v,mask):
        a=q.float().mul_(128**(-.25))
        b=k.float().mul_(128**(-.25))
        s=(a@b.transpose(-1,-2)).add_(mask)
        return (s.softmax(-1)@v.float()).bfloat16()
    def less(q,k,v,index):
        a=q.float().mul_(128**(-.25))
        b=k.index_select(-2,index).float().mul_(128**(-.25))
        s=a@b.transpose(-1,-2)
        return (s.softmax(-1)@v.index_select(-2,index).float()).bfloat16()
    def call(q,k,v,*args,**kw):
        nonlocal once_mask
        if q.shape!=(1,32,440,128):return orig(q,k,v,*args,**kw)
        m=kw['attn_mask']
        if phase=='survey':
            if not captured:captured.append((q,k,v,m))
            return orig(q,k,v,*args,**kw)
        assert not args and kw['dropout_p']==0 and not kw['is_causal'] and m.stride(2)==0
        counter.append(1)
        if once_mask is None:
            once_mask=m[0,0,0].float() if phase=='traced' else torch.nonzero(m[0,0,0]==0).flatten()
        if phase=='traced':return module(q,k,v,once_mask)
        return smaller(q,k,v,once_mask)
    def predict(key,label,sample):
        nonlocal phase,once_mask
        phase=label
        counter.clear()
        once_mask=None
        F.scaled_dot_product_attention=orig if label=='original' else call
        try:
            z=net.predict_action_batch(env_obs=cases[key][0],do_sample=sample,temperature=1.6,top_k=-1,calculate_values=False)
        finally:F.scaled_dot_product_attention=orig
        if label not in ('original','survey'):assert len(counter)==32
        return z
    def elapsed(fn,inner=1):
        torch.npu.synchronize()
        t=time.perf_counter_ns()
        for _ in range(inner):value=fn()
        torch.npu.synchronize()
        return (time.perf_counter_ns()-t)/1e6/inner,value
    with torch.inference_mode():
        predict((0,0),'survey',True)
        q,k,v,m=captured[0]
        bias=m[0,0,0].float()
        idx=torch.nonzero(m[0,0,0]==0).flatten()
        assert choose(bias.tolist())=='tested' and idx.numel()==342
        ref=orig(q,k,v,attn_mask=m)
        plan={}
        for label,fn,meta in [('traced',full,bias),('compact',less,idx)]:
            ms,f=elapsed(lambda:torch.jit.trace(fn,(q,k,v,meta),check_trace=False))
            if label=='traced':module=f
            else:smaller=f
            first,y=elapsed(lambda:f(q,k,v,meta))
            plan[label]=dict(trace_ms=ms,first_ms=first,first_diff=(y-ref).abs().max().item())
        # Additional rectangular lengths, same typed shapes, no change of selection logic.
        tests=[]
        for n in (1,7,31,127,341,342,343,440):
            ids=torch.arange(n,device=q.device)
            mask=torch.arange(440,device=q.device)<n
            pre=orig(q,k,v,attn_mask=mask.view(1,1,1,440))
            diff=(pre-smaller(q,k,v,ids)).abs()
            tests.append([n,diff.max().item(),(diff!=0).sum().item()])
        print('trace',plan,tests,flush=True)
        labels=['original','traced','compact']
        for i in range(3):
            for name in labels:predict((0,0),name,True)
        peaks={}
        for name in labels:
            once_mask=None
            torch.npu.synchronize()
            torch.npu.reset_peak_memory_stats()
            prior=torch.npu.memory_allocated()
            predict((0,0),name,True)
            torch.npu.synchronize()
            peaks[name]=torch.npu.max_memory_allocated()-prior
        hook=net.language_model.register_forward_hook(keep)
        scores=[]
        for key,(x,tokens) in cases.items():
            record=dict(key=key,modes={})
            for name in labels:
                actions,out=predict(key,name,False)
                values=log.pop().float().cpu()
                chosen=out['forward_inputs']['action_tokens'].reshape(1,56).long().cpu()-31744
                assert torch.equal(values.argmax(-1),chosen)
                lp=(values/1.6).log_softmax(-1)
                if name=='original':
                    old,raw,act=lp,chosen,actions.float().cpu()
                else:
                    err=(lp-old).gather(2,tokens[...,None])
                    record['modes'][name]=dict(flip=(raw!=chosen).sum().item(),action=(act-actions.float().cpu()).abs().max().item(),
                        logp=err.abs().max().item(),sum=err.sum().item(),tv=((lp.exp()-old.exp()).abs().sum(-1)*.5).max().item())
            scores.append(record)
        hook.remove()
        times=[]
        for rep in range(2):
            order=list(cases)
            rng.shuffle(order)
            for key in order:
                opts=labels.copy()
                rng.shuffle(opts)
                for name in opts:
                    ms,_=elapsed(lambda:predict(key,name,True))
                    times.append(['dev' if key[0]<4 else 'hold',*key,rep,name,ms])
    return dict(device=torch.npu.get_device_name(0),plan=plan,memory=peaks,tail=tests,scores=scores,trials=times)
def check(d):
    assert choose([0.]*440)=='tested'
    assert all(choose(row)=='original' for row in [[-.2]*440,[-3.3895313892515355e38]*440,[0.]*439])
    assert choose([0.]*440,drop=.1)=='original' and choose([0.]*440,verified_model=False)=='original'
    print(d['plan'],d['tail'],d['memory'])
    assert len(d['scores'])==95 and len(d['trials'])==570
    for key in ('dev','hold'):
        for m in ('original','traced','compact'):
            ts=[r[-1] for r in d['trials'] if r[-2]==m and r[0]==key]
            print(key,m,round(median(ts),4),round(sorted(ts)[math.ceil(.95*len(ts))-1],4),end=' ')
            if m=='original':print();continue
            s=[r['modes'][m] for r in d['scores'] if (r['key'][0]<4)==(key=='dev')]
            print(sum(r['flip'] for r in s),*[round(max(abs(r[f]) for r in s),6) for f in ('logp','tv','action')])
if __name__=='__main__':
    saved='--records' in sys.argv
    d=json.loads(P.read_text()) if saved else run()
    check(d)
    if not saved:P.write_text(json.dumps(d,indent=2)+'\n')
    elif '--repeat' not in sys.argv:check(json.loads(P.with_name('L49-compact-repeat.json').read_text()))
