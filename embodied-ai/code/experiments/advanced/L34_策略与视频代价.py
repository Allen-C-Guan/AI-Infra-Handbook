"""Cost calibration, not a concurrent cluster run. Real SmolVLA predictions and a synthetic video attention load."""
from pathlib import Path
from statistics import median
import json,sys,random,math,gc,weakref
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/advanced/L34-cost.json'
FRAMES=[4,19,47,54,70,95,111,126]

def run():
    from action_graph import Actor,Block,timed,torch
    rng=random.Random(321)
    with torch.inference_mode():
        net=Actor()
        one=[net.batch([i]) for i in FRAMES]
        two=[net.batch(FRAMES[j:j+2]) for j in range(0,8,2)]
        gold=[net.reference(*x) for x in one]
        # L33 did not establish a reliable gain for a longer graph; select one-step replay.
        plan={1:Block(net,*one[0],1),2:Block(net,*two[0],1)}
        # Check lifetime before and after replacing the method, without replaying a freed address.
        stray=weakref.ref(net.specialize(one[0][1],plan[1].t[0]))
        kept=weakref.ref(plan[1].mask)
        net.m.embed_suffix=net.orig
        gc.collect()
        lifetimes=dict(unowned=stray() is not None,retained=kept() is not None)
        print('mask ownership',lifetimes,flush=True)
        assert not lifetimes['unowned'] and lifetimes['retained']
        def policy(key,j):
            n=2 if key=='pair' else 1
            x=two[j] if n==2 else one[j]
            f=net.reference if key=='direct' else plan[n].run
            y,t=timed(lambda:f(*x))
            ref=torch.cat(gold[j*n:(j+1)*n],dim=0)
            return dict(ms=t,frames=FRAMES[j*n:(j+1)*n],error=(y-ref).abs().max().item())
        fns=['direct','single','pair']
        for k in fns:
            for _ in range(2):policy(k,0)
        records={k:[] for k in fns}
        for trial in range(5):
            gc.collect()
            jobs=[(k,j) for k in fns for j in range(4 if k=='pair' else 8)]
            rng.shuffle(jobs)
            for k,j in jobs:records[k].append(dict(trial=trial,**policy(k,j)))
        # A controlled surrogate: 4 x 32 x 32 projected video positions, eight heads.
        torch.manual_seed(2190)
        q=torch.randn(1,8,4096,64,dtype=torch.bfloat16,device=net.dev)
        key=torch.randn_like(q)
        value=torch.randn_like(q)
        def advance(u,n):
            for _ in range(n):
                att=torch.nn.functional.scaled_dot_product_attention(u,key,value,dropout_p=0.,is_causal=False)
                u=u+att*.125
            return u
        def video(groups):
            u=q
            for _ in range(groups):
                u=advance(u,32//groups)
                torch.npu.synchronize()
            return u
        target=video(1)
        assert torch.isfinite(target).all()
        v={str(g):[] for g in (1,4,16)}
        for j in range(-2,11):
            order=[1,4,16]
            rng.shuffle(order)
            for g in order:
                u,t=timed(lambda:video(g))
                assert torch.equal(u,target)
                if j>=0:v[str(g)].append(t)
        return dict(lifetimes=lifetimes,device=torch.npu.get_device_name(0),frames=FRAMES,strategy=records,steps=32,video_ms=v,
                    video_shape=list(q.shape),kv_bytes=[p.prefix_bytes for p in plan.values()])

def audit(d):
    assert d['frames']==FRAMES
    for k,rows in d['strategy'].items():
        assert len(rows)==(20 if k=='pair' else 40)
        assert all(sorted(i for r in rows if r['trial']==t for i in r['frames'])==FRAMES for t in range(5))
        assert max(x['error'] for x in rows)<1e-4
        print(k,median(r['ms'] for r in rows),max(r['ms'] for r in rows),max(r['error'] for r in rows))
    for k,t in d['video_ms'].items():
        assert len(t)==11 and min(t)>0
        print('attention groups',k,median(t))

if __name__=='__main__':
    saved='--records' in sys.argv
    data=json.loads(OUT.read_text()) if saved else run()
    if not saved:OUT.write_text(json.dumps(data,indent=2)+'\n')
    audit(data)
