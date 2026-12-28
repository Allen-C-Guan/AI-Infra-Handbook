"""Interleaved, complete CPU requests. Report every first call separately, no profiler or recorder."""
from pathlib import Path
import sys,os,time,random,statistics
def main(root,seed):
    root=root.resolve();root.mkdir()
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    os.environ['TORCHINDUCTOR_CACHE_DIR']=str(root/'cache')
    from workload import t,series,rollout,functions,reference
    from sample import write,metadata
    t.set_num_threads(1);t.set_num_interop_threads(1)
    cases=[]
    for n in [4,256]:
        t._dynamo.reset()
        jobs=functions(True)
        for steps,change in ((1,False),(8,False),(8,True)):
            frames,q=series(n,change,steps)
            expected=t.tensor(reference(frames,q));logged=expected[-1,0].item()
            generator=random.Random(seed+len(cases))
            labels=list(jobs)
            def run(k):
                start=time.perf_counter_ns()
                value,report=rollout(frames,q,k,jobs[k])
                us=(time.perf_counter_ns()-start)/1000
                assert t.equal(value,expected)and report==logged
                return us
            generator.shuffle(labels)
            first={k:run(k)for k in labels}
            for _ in range(4):
                generator.shuffle(labels)
                for k in labels:run(k)
            schedule=[];raw={k:[]for k in labels}
            for _ in range(41):
                generator.shuffle(labels);schedule.append(labels.copy())
                for k in labels:raw[k].append(run(k))
            median={k:statistics.median(v)for k,v in raw.items()}
            pair={}
            for a,b in [('redundant','plan'),('recheck','plan'),('plan','eager'),('where','cond'),('bucket','where'),('vector','plan'),('vector','where')]:
                v=[x-y for x,y in zip(raw[a],raw[b])]
                pair[a+'-'+b]=dict(median=statistics.median(v),negative=sum(z<0 for z in v))
            print(n,steps,change,median,flush=True)
            cases.append(dict(rows=n,steps=steps,changing=change,layout=list(map(metadata,frames[0][1])),
                log=logged,first=first,order=schedule,us=raw,median=median,pair=pair))
    write(root/'result.json',dict(arch=os.uname().machine,seed=seed,cpu=sorted(os.sched_getaffinity(0)),
        warmup=4,threads=t.get_num_threads(),version=t.__version__,runs=cases))
if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
