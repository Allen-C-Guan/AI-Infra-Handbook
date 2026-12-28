"""Same resident incoming tensor and owned contiguous answer. Re-test padding after capture."""
from workload import *
from tiles import initialise
from measure import timing
def main(root,seed):
    ext=initialise()
    wait=t.npu.synchronize
    root=root.resolve();root.mkdir()
    data=problem('base')
    ref=gold(data)[0]
    x,i,j,w=[a.npu() for a in data[:4]]
    sources=[x,x.neg()]
    static=t.empty_like(x)
    def kernel(f,a):
        rows=a if f==37 else t.nn.functional.pad(a,(0,f-37))
        r=aggregate(rows,i,j,w)
        return r[:,:37].contiguous()
    stream=t.npu.Stream()
    slot=0
    def bind(f):
        static.copy_(x);wait()
        with t.npu.stream(stream):
            for _ in range(5):kernel(f,static)
        wait()
        g=t.npu.NPUGraph()
        start=time.perf_counter_ns()
        with t.npu.graph(g,stream=stream):
            output=kernel(f,static)
        wait()
        def replay():
            static.copy_(sources[slot])
            g.replay()
            return output.clone()
        y=replay();wait()
        cost=(time.perf_counter_ns()-start)/1000
        compare(y,(ref,))
        return replay,cost
    jobs={};setup={}
    order=[37,40,64];random.Random(seed).shuffle(order)
    for f in order:
        jobs['raw'+str(f)]=lambda size=f:kernel(size,sources[slot])
        jobs['graph'+str(f)],setup[str(f)]=bind(f)
    wait()
    def check(k,y):
        compare(y,(ref,))
        assert y.is_contiguous() and y.size()==x.size()
    proofs={}
    for k,fn in jobs.items():
        slot=0
        first=fn()
        slot=1
        second=fn()
        wait()
        check(k,first)
        compare(second,(-ref,))
        assert first.data_ptr()!=second.data_ptr()
        proofs[k]=[describe(first),describe(second)]
    slot=0
    single=timing(jobs,wait,check,seed,41)
    def sequence(fn):
        nonlocal slot
        out=[]
        for step in range(8):
            slot=step%2
            out.append(fn())
        slot=0
        return out
    def validate(k,ys):
        assert len({v.data_ptr() for v in ys})==8 and all(v.is_contiguous() for v in ys)
        compare(ys,[ref if a%2==0 else -ref for a in range(8)])
    many=timing({k:lambda fn=fn:sequence(fn)for k,fn in jobs.items()},wait,validate,seed+1,41)
    print('ONCE',single['median'],flush=True)
    print('EIGHT',many['median'],flush=True)
    save(root/'result.json',dict(device=t.npu.get_device_name(0),torch=t.__version__,ext=ext.__version__,
        setup=setup,order=order,proofs=proofs,single=single,many=many))
if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
