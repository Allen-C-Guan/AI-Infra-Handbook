"""Measure requests separately from profiling. Host-resident CPU or device-resident NPU inputs."""
from workload import *
def timing(jobs,wait,validate,seed,reps=31):
    rng=random.Random(seed);names=list(jobs);rng.shuffle(names)
    def once(k):
        wait()
        a=time.perf_counter_ns();v=jobs[k]();h=time.perf_counter_ns();wait();end=time.perf_counter_ns()
        validate(k,v);del v
        return [(h-a)/1000,(end-a)/1000]
    first={k:once(k)for k in names}
    stamp={k:[]for k in names};orders=[]
    for rep in range(-5,reps):
        rng.shuffle(names)
        if rep>=0:orders.append(names.copy())
        for k in names:
            row=once(k)
            if rep>=0:stamp[k].append(row)
    return dict(seed=seed,first=first,orders=orders,samples=stamp,
        median={k:statistics.median(z[1]for z in v)for k,v in stamp.items()})
def batched(tag,dev,wait,seed):
    # Disjoint node ID spaces. All three options return [8*N, F], no broadcast output.
    x,i,j,w,dy,a,b=problem(tag);n,f=x.shape;m=len(i)
    rows=t.cat([(x if k%2==0 else -x)for k in range(8)])
    src=t.cat([i+k*n for k in range(8)]);dst=t.cat([j+k*n for k in range(8)])
    edge=w.repeat(8,1)
    y=gold((x,i,j,w,dy,a,b))[0]
    ans=t.cat([y if k%2==0 else -y for k in range(8)])
    rows,src,dst,edge,i,j,w=[v.to(dev)for v in (rows,src,dst,edge,i,j,w)]
    parts=rows.split(n)
    def many(barrier):
        out=[]
        for v in parts:
            out.append(aggregate(v,i,j,w))
            if barrier:wait()
        return t.cat(out)
    def single():return aggregate(rows,src,dst,edge)
    jobs={'single':single,'end':lambda:many(False),'every':lambda:many(True)}
    z=timing(jobs,wait,lambda k,v:compare(v,(ans,)),seed)
    return dict(rows=n,width=f,edges=m,expected=describe(ans),times=z)
def run(root,seed,npu):
    dev,wait,about=context(npu)
    root=root.resolve();root.mkdir()
    z=dict(npu=npu,torch=t.__version__,revision=t.version.git_version,seed=seed,about=about,cases={},batch={})
    tags=list(CASES)
    if seed%2==0:tags.reverse()
    for j,tag in enumerate(tags):
        data=problem(tag);ref=gold(data)
        r=z['cases'][tag]=contract(data,ref)
        jobs=prepare(data,dev)
        wait()
        r['audit_us']=audit(jobs,data,ref,wait)
        expected={'graph':ref[:1],'gather':(data[0].index_select(0,data[1]),),'write':ref[:1],
                  'matrix':ref[3:],'train':ref[:3]}
        r['times']=timing(jobs,wait,lambda k,v:compare(v,expected[k]),seed+j)
        print('BENCH',tag,r['times']['median'],flush=True)
        save(root/(tag+'.json'),r)
        del data,ref,jobs,expected
    for j,k in enumerate(['tiny','medium','base']):
        r=z['batch'][k]=batched(k,dev,wait,seed+100+j)
        print('BATCH',k,r['times']['median'],flush=True)
    save(root/'result.json',z)
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]),'--npu'in sys.argv)
