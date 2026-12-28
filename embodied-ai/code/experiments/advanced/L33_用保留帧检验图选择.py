"""Search graph unroll factors on a fixed scene. Use separate frame indices for tuning and checking."""
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import json,sys,random,math,gc
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/advanced/L33.json'
TRAIN=[10,34,57,81,103,129]
HOLD=[15,44,55,62,90,107,123,132]
CAND=[1,2,5,10]
SLO=5 # Maximum number of solver steps in a single replay. Not milliseconds.

def select(rows,keys):
    rank=[]
    for k in keys:
        item=[r for r in rows if r['k']==k]
        if k<=SLO and item and max(r['err'] for r in item)<=1e-4:
            rank.append((median(r['ms'] for r in item),k))
    return min(rank)[1]

def evaluate():
    from action_graph import Actor,Block,torch,timed
    with torch.inference_mode():
        actor=Actor()
        cache={}
        # Prepare images/noise on the device once. Reference execution is timed separately.
        for i in TRAIN+HOLD:
            x,z=actor.batch([i])
            cache[i]=[x,z,actor.reference(x,z)]
        x,z,ref=cache[TRAIN[0]]
        built=[]
        plans={}
        torch.npu.synchronize()
        begin=perf_counter_ns()
        for k in CAND:
            mem=torch.npu.memory_allocated(0)
            plan,ms=timed(lambda:Block(actor,x,z,k))
            plans[k]=plan
            for _ in range(2):a=plan.run(x,z)
            warm_err=float((a-ref).abs().max())
            built.append(dict(k=k,build=ms,capture=plan.capture_ms,bytes=torch.npu.memory_allocated(0)-mem,
                         kv=plan.prefix_bytes,err=warm_err))
            print(built[-1],flush=True)
        rnd=random.Random(2104)
        def sample(frames,keys,reps):
            rows=[]
            for rep in range(reps):
                if "--repeat" in sys.argv:gc.collect()
                order=list(frames)
                rnd.shuffle(order)
                for i in order:
                    x,z,y=cache[i]
                    group=list(keys)
                    rnd.shuffle(group)
                    for k in group:
                        a,t=timed(lambda:actor.reference(x,z) if k==0 else plans[k].run(x,z))
                        rows.append(dict(rep=rep,frame=i,k=k,ms=t,err=(a-y).abs().max().item()))
            return rows
        tune=sample(TRAIN,CAND,4)
        best=select(tune,CAND)
        search_ms=(perf_counter_ns()-begin)*1e-6
        hold=sample(HOLD,sorted({0,1,2,best,10}),4)
        stale=plans[best].run(*cache[TRAIN[0]][:2])
        stale=plans[best].run(*cache[HOLD[-1]][:2],refresh=False)
        return dict(device=torch.npu.get_device_name(0),built=built,tune=tune,winner=best,search_ms=search_ms,
                    hold=hold,stale=(stale-cache[HOLD[-1]][2]).abs().max().item())

def verify(d):
    assert d['winner']==select(d['tune'],CAND) and set(TRAIN).isdisjoint(HOLD)
    assert d['stale']>.001
    print('winner',d['winner'],'search',d['search_ms'],'negative',d['stale'])
    for name,frames in [('tune',TRAIN),('hold',HOLD)]:
        rows=d[name]
        assert set(r['frame'] for r in rows)==set(frames)
        for k in sorted(set(r['k'] for r in rows)):
            sub=[x for x in rows if x['k']==k]
            assert len(sub)==4*len(frames)
            assert max(a['err'] for a in sub)<1e-4 and min(a['ms'] for a in sub)>0
            print(name,k,median(a['ms'] for a in sub),max(a['err'] for a in sub))

if __name__=='__main__':
    saved='--records' in sys.argv
    if '--repeat' in sys.argv:OUT=OUT.with_name('L33-repeat.json')
    r=json.loads(OUT.read_text()) if saved else evaluate()
    verify(r)
    if saved and OUT.name=='L33.json':
        repeat=OUT.with_name("L33-repeat.json")
        if repeat.exists():verify(json.loads(repeat.read_text()))
    if not saved:OUT.write_text(json.dumps(r,indent=2)+'\n')
