"""Measure the two sides separately and after a fork. No conversion to the classroom 100 ms."""
import torch as t
from time import perf_counter_ns as clock
import random
def study(seed,power):
    x=t.ones(2**power,device='npu:0')
    y=t.full_like(x,2.)
    a,b=t.empty_like(x),t.empty_like(y)
    cached=x+12.
    left,right=t.npu.Stream(),t.npu.Stream()
    host=t.npu.current_stream()
    shared=[x,y,a,b,cached]
    def work(source,output,n):
        t.add(source,1,out=output)
        for _ in range(n-1):output.add_(1.)
        return output
    def once(policy):
        root,s0,e0,s1,e1,done=[t.npu.Event(enable_timing=True)for _ in range(6)]
        t.npu.synchronize()
        start=clock()
        root.record(host)
        l,r=(None,None)
        def submit(stream,s,e,src,out,n):
            with t.npu.stream(stream):
                stream.wait_event(root)
                s.record(stream)
                z=work(src,out,n)
                e.record(stream)
            return z
        if policy=='BA':r=submit(right,s1,e1,y,b,10)
        if policy in ('A','AB','BA'):l=submit(left,s0,e0,x,a,12)
        if policy=='cut':l=cached
        if policy in ('B','AB','cut'):r=submit(right,s1,e1,y,b,10)
        if l is a:host.wait_event(e0)
        if r is b:host.wait_event(e1)
        if l is not None and r is not None:out=l+r
        else:out=l if r is None else r
        done.record(host)
        posted=clock()
        done.synchronize()
        stop=clock()
        ref=13 if policy=='A'else 12 if policy=='B'else 25
        assert t.equal(out,t.full_like(out,ref))
        def stamp(s,e):
            return [1000*root.elapsed_time(s),1000*s.elapsed_time(e),1000*root.elapsed_time(e)]
        return dict(a=stamp(s0,e0)if l is a else None,b=stamp(s1,e1)if r is b else None,
                    joined=1000*root.elapsed_time(done),submit=(posted-start)/1000,wall=(stop-start)/1000,
                    value=ref)
    names=['A','B','AB','BA','cut']
    first={k:once(k)for k in names};rows=[]
    rng=random.Random(seed)
    for i in range(-3,19):
        rng.shuffle(names)
        sample={k:once(k)for k in names}
        if i>=0:rows.append(sample)
    return dict(n=x.numel(),seed=seed,warm=3,first=first,rows=rows)
if __name__=='__main__':
    import torch_npu,sys,json,os
    assert os.environ.get('ASCEND_RT_VISIBLE_DEVICES','').isdigit()and t.npu.device_count()==1
    t.npu.set_device(0)
    assert '950DT'in t.npu.get_device_name(0)
    result=study(441,24)
    with open(sys.argv[1],'x')as f:json.dump(result,f)
    print('hardware events',result['rows'][0],flush=True)
