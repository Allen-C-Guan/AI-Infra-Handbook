"""Real serialized mixed execution on 950DT. Arrival times: recorded think times, not live environments."""
from pathlib import Path
from time import perf_counter_ns,sleep
from statistics import median
import heapq,sys,json,gc
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/advanced/L34-live.json'
FRAMES=[4,19,47,54,70,95,111,126]

def capture():
    from action_graph import Actor,Block,torch
    sync=torch.npu.synchronize
    with torch.inference_mode():
        a=Actor()
        single=[a.batch([j]) for j in FRAMES]
        truth=[a.reference(*x) for x in single]
        pairs={(i,j):a.batch([FRAMES[i],FRAMES[j]]) for i in range(8) for j in range(8) if i!=j}
        plans={1:Block(a,*single[0],1),2:Block(a,*pairs[0,1],1)}
        a.m.embed_suffix=a.orig
        gc.collect()
        for n,x in [(1,single[0]),(2,pairs[0,1])]:
            for _ in range(4):plans[n].run(*x)
        torch.manual_seed(2190)
        q,k,v=[torch.randn((1,8,4096,64),dtype=torch.bfloat16,device=a.dev) for _ in range(3)]
        def step(x):
            for _ in range(32):
                x=x+torch.nn.functional.scaled_dot_product_attention(x,k,v,dropout_p=0.,is_causal=False)*.125
            return x
        def clip():
            t=q
            for _ in range(16):t=step(t)
            return t
        correct=clip()
        assert torch.isfinite(correct).all()
        def case(split):
            env={}
            for i in range(8):
                for row in json.loads((ROOT/f'results/series/online/member{i}.json').read_text())['blocks']:
                    env[i,row['j']]=round(row['env_s']*1e6)
            act=[(0,i,0) for i in range(8)]
            back=[(250000*i,i,0) for i in range(36)]
            context={}
            out=[]
            videos=[]
            trace=[]
            sync()
            base=torch.npu.memory_allocated()
            torch.npu.reset_peak_memory_stats(0)
            t0=perf_counter_ns()
            us=lambda:(perf_counter_ns()-t0)//1000
            while act or back:
                now=us()
                if act and act[0][0]<=now:
                    batch=[heapq.heappop(act)]
                    if act and act[0][0]<=now:batch.append(heapq.heappop(act))
                    ids=tuple(x[1] for x in batch)
                    data=single[ids[0]] if len(ids)==1 else pairs[ids]
                    y=plans[len(ids)].run(*data)
                    sync()
                    finish=us()
                    trace.append(['action',now,finish,batch])
                    for pos,(arr,i,j) in enumerate(batch):
                        out.append((i,y[pos]))
                        if (i,j+1) in env:heapq.heappush(act,(finish+env[i,j],i,j+1))
                elif back and back[0][0]<=now:
                    arr,i,j=heapq.heappop(back)
                    z=step(context.pop(i,q)) if split else clip()
                    sync()
                    finish=us()
                    trace.append(['attention',now,finish,[[arr,i,j]]])
                    if split and j<15:
                        context[i]=z
                        heapq.heappush(back,(finish,i,j+1))
                    else:videos.append((z,finish))
                else:
                    wake=min(x[0][0] for x in (act,back) if x)
                    remain=wake-us()
                    if remain>0:sleep(remain/1e6)
            peak=torch.npu.max_memory_allocated()-base
            assert len(out)==95 and len(videos)==36 and len(context)==0
            err=max((t-truth[i][0]).abs().max().item() for i,t in out)
            match=all(torch.equal(t,correct) for t,d in videos)
            return dict(split=split,max_error=err,video_exact=match,peak=peak,trace=trace)
        rows=[]
        for cut in [False,True,True,False,False,True]:
            r=case(cut)
            rows.append(r)
            print(audit(r),flush=True)
    return dict(device=torch.npu.get_device_name(0),records=rows)

def audit(r):
    assert r['max_error']<1e-4 and r['video_exact']
    act={}
    clip={}
    previous=0
    busy=0
    pairs=0
    for tag,t,d,b in r['trace']:
        assert previous<=t<=d and max(row[0] for row in b)<=t
        previous=d
        busy+=d-t
        if tag=='attention':
            _,idx,j=b[0]
            assert j==clip.get(idx,[-1])[0]+1
            clip[idx]=[j,d]
        else:
            pairs+=len(b)==2
            for a,i,j in b:
                assert (i,j) not in act
                act[i,j]=d-a
    assert len(clip)==36 and len(act)==95 and all(x[0]==(15 if r['split'] else 0) for x in clip.values())
    return [r['split'],sum(x<=250000 for x in act.values()),sum(v[1]<=12000000 for v in clip.values()),
        sorted(act.values())[90]/1000,previous/1e6,busy/1e6,pairs,r['peak']]

if __name__=='__main__':
    saved='--records' in sys.argv
    if '--repeat' in sys.argv:OUT=OUT.with_name('L34-live-repeat.json')
    out=json.loads(OUT.read_text()) if saved else capture()
    assert len(out['records'])==6
    for r in out['records']:print(audit(r))
    if saved and OUT.name=='L34-live.json':
        for r in json.loads(OUT.with_name('L34-live-repeat.json').read_text())['records']:print('repeat',audit(r))
    if not saved:OUT.write_text(json.dumps(out,indent=1)+'\n')
