"""Measure amortized synchronous host time for equal work. Never enqueue Torch work between raw launches."""
from action_map import ROOT,Engine,LIB
import math,time,sys,random,json,statistics,hashlib
P=ROOT/'results/advanced/L39.json'
def hash_source():return hashlib.sha256((ROOT/'experiments/advanced/action.asc').read_bytes()).hexdigest()
def run():
    import torch,torch_npu
    torch.npu.set_device(0)
    engine=Engine()
    randomizer=random.Random(3109)
    traces=[]
    for n in [56,16385,262147,4194307,16777219]:
        idx=torch.arange(n,dtype=torch.int32,device='npu')
        x=(idx%1025-512).float()/256.
        src=x.cpu()
        ref=(src*0.375+0.125).clamp(-.25,.5)
        target=torch.full((n+128,),-1337.,device='npu')
        y=target[64:64+n]
        def baseline():
            torch.mul(x,0.375,out=y)
            y.add_(.125)
            y.clamp_(-.25,.5)
        funcs=[('pytorch',0,0,0,baseline)]
        for t in (256,1024,4096,8192):
            for b in ([1,32] if n in (262147,4194307) else [32]):
                for depth in (1,2):
                    funcs.append(('custom',t,b,depth,engine.bind(x,y,t,b,depth)))
        inner=100 if n<1000000 else 32
        def valid():
            out=target.cpu()
            assert torch.equal(out[64:64+n],ref)
            assert bool(((out[:64]==-1337.)&(out[64+n:]==-1337.)).all())
        for *_,fn in funcs:
            y.fill_(-99.)
            torch.npu.synchronize()
            fn()
            torch.npu.synchronize()
            valid()
            for _ in range(5):fn()
            torch.npu.synchronize()
        for trial in range(9):
            randomizer.shuffle(funcs)
            for label,t,b,depth,fn in funcs:
                torch.npu.synchronize()
                before=time.perf_counter_ns()
                for i in range(inner):fn()
                torch.npu.synchronize()
                duration=time.perf_counter_ns()-before
                valid()
                traces.append(dict(n=n,trial=trial,tile=t,cores=b,buffers=depth,ns=duration,inner=inner,checked=True))
    return dict(device=torch.npu.get_device_name(0),source=hash_source(),binary=hashlib.sha256(LIB.read_bytes()).hexdigest(),traces=traces)
def aggregate(d):
    points={}
    for r in d['traces']:
        assert r['checked'] and r['ns']>0
        key=tuple(r[k] for k in ('n','tile','cores','buffers'))
        points.setdefault(key,[]).append(r['ns']/1000/r['inner'])
    assert len(points)==61
    for (n,t,b,depth),samples in points.items():
        assert len(samples)==9
        if t:
            grid=min(b,(n+t-1)//t)
            assert 2*t*4*depth<=131072 and t%8==0
            tiles=(n+t-1)//t
            counts=[(tiles+grid-1-i)//grid for i in range(grid)]
            assert max(counts)-min(counts)<=1 and sum(counts)==tiles
            assert tiles*t-n<t
    return points
def check(d):
    assert d['source']==hash_source()
    points=aggregate(d)
    for key,times in sorted(points.items()):
        print(*key,*(round(fn(times),3) for fn in (min,statistics.median,max)))
if __name__=='__main__':
    saved='--records' in sys.argv
    d=json.loads(P.read_text()) if saved else run()
    check(d)
    if not saved:P.write_text(json.dumps(d,indent=2)+'\n')
