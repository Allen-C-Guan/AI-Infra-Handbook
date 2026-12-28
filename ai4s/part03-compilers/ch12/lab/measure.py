"""Measure only the named CPU interval. Recheck the whole returned payload outside the timer."""
import os,sys,statistics,time,random
from pathlib import Path
def main(root,seed):
    root=root.resolve();root.mkdir()
    os.environ['TORCHINDUCTOR_CACHE_DIR']=str(root/'cache')
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    from fields import t,mesh,mesh_args,reference,store,meta,digest,flat
    t.set_num_threads(1)
    t.set_num_interop_threads(1)
    def bigger(n,c):
        x=(t.arange(n*c).view(n,c)%13-6).float()
        j=t.arange(n).repeat_interleave(4)
        i=(j+t.arange(1,5).repeat(n))%n
        w=(t.arange(j.numel())%5-2).view(-1,1).float()
        return x,i,j,w
    def run(args,index):
        t._dynamo.reset() # new capture population per shape, outside all timers
        truth,edges=reference(args)
        y=t.tensor(truth);m=t.tensor(edges)
        def make(expand,keep):
            def invoke(x,i,j,w):return mesh(x,i,j,w,expand,keep)
            return invoke
        names={'short':make(False,False),'long':make(True,False),'expose':make(False,True)}
        jobs={k:t.compile(fn,fullgraph=True,dynamic=False,backend='inductor')for k,fn in names.items()}
        jobs['eager']=names['short']
        def one(key,count):
            fn=jobs[key]
            t0=time.perf_counter_ns()
            for _ in range(count):output=fn(*args)
            took=(time.perf_counter_ns()-t0)/(1000*count)
            if key=='expose':
                actual,message=output
                assert t.equal(message,m)
            else:actual=output
            assert t.equal(actual,y)
            return took
        rand=random.Random(seed+index)
        order=list(jobs)
        rand.shuffle(order);first={k:one(k,1) for k in order}
        for _ in range(5):
            rand.shuffle(order)
            for k in order:one(k,1)
        schedule=[];items={k:[]for k in order}
        count=[20,10,3][index]
        for _ in range(41):
            rand.shuffle(order);schedule.append(order[:])
            for key in order:items[key].append(one(key,count))
        deltas={}
        for k in ('long','expose','eager'):
            gaps=[z-r for z,r in zip(items[k],items['short'])]
            deltas[k]=dict(median=statistics.median(gaps),faster=sum(g<0 for g in gaps))
        return dict(shape=list(args[0].shape),edges=list(args[1].shape),input=[meta(v) for v in args],
              checksum=[digest(v.numpy().tobytes().hex())for v in args],first_us=first,warm=5,rounds=41,count=count,
              schedule=schedule,raw_us=items,median_us={k:statistics.median(v) for k,v in items.items()},
              differences=deltas,bytes=[y.nbytes,m.nbytes])
    data=[]
    for i,args in enumerate([mesh_args(),bigger(64,16),bigger(2048,16)]):
        p=run(args,i);data.append(p)
        print(p['shape'],p['median_us'],p['differences'],flush=True)
    store(root/'record.json',dict(seed=seed,affinity=sorted(os.sched_getaffinity(0)),
              threads=t.get_num_threads(),arch=os.uname().machine,torch=t.__version__,runs=data))
if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
