"""Paired one-step CPU scope. No profiler during the timed path; reset weights outside."""
import torch as t
from pathlib import Path
import json,sys,time,random,copy,statistics,platform,math
from build import compile_at
from plans import example,result,compare,update,run
from memory import cpu

def candidates(n,order):
    yield 'full',n
    for w in (16,37,80):
        if w<n:
            yield 'deferred',w
            yield 'immediate',w
    yield 'region',n
    yield 'jvp',n
    if order==2:
        yield 'checkpoint_blocks',37
        yield 'model',n
        yield 'reencode',n
    yield 'graph',n

def measure(n,order,seed,rounds):
    t.compiler.reset()
    m,z=example(n);init=copy.deepcopy(m.state_dict())
    want=run(z,m,'full',n,order)
    args={f'{k}/{w}':(k,w) for k,w in candidates(n,order)}
    rnd=random.Random(seed);order_keys=list(args)
    sam={};compiled=None
    for key,(kind,w) in args.items():
        if kind=='graph':
            start=time.perf_counter_ns()
            compiled=compile_at(m,order,'directions','aot_eager')
            wrap=time.perf_counter_ns()-start
        sam[key]=dict(us=[],wrapper_ns=wrap if kind=='graph'else 0)
    def once(key):
        m.load_state_dict(init);m.zero_grad(set_to_none=True)
        k,w=args[key];fn=compiled if k=='graph'else None
        start=time.perf_counter_ns()
        loss=update(m,z,k,w,order,fn)
        us=(time.perf_counter_ns()-start)/1e3
        q=compare(result(m,loss),want)
        if not q['accepted']:raise AssertionError((key,q))
        return us,q
    rnd.shuffle(order_keys);first_order=order_keys.copy()
    for key in first_order:
        first,diff=once(key)
        sam[key].update(initial=first,check=diff)
    schedule=[]
    for j in range(rounds+2):
        rnd.shuffle(order_keys)
        if j>=2:schedule.append(order_keys.copy())
        for key in order_keys:
            us,_=once(key)
            if j>=2:sam[key]['us'].append(us)
    for key,(k,w)in args.items():
        m.load_state_dict(init)
        mem,check=cpu(m,z,k,w,order,compiled if k=='graph'else None)
        assert compare(check,want)['accepted']
        sample=sam[key];sample.update(memory=mem,median=statistics.median(sample['us']),
                                         p90=sorted(sample['us'])[math.ceil(.9*rounds)-1])
    print(n,order,[(k,round(val['median']),val['memory']['peak'])for k,val in sam.items()],flush=True)
    return dict(n=n,derivative_order=order,seed=seed,first_order=first_order,permutations=schedule,candidates=sam)
def main(dest,seed):
    t.set_num_threads(1)
    trials=[measure(n,o,seed+j,15) for j,(n,o) in enumerate([(160,2),(160,1),(160,0),(40,2),(320,2)])]
    data=dict(torch=t.__version__,arch=platform.machine(),threads=t.get_num_threads(),backend='aot_eager',
              rounds=15,warmup=2,groups=trials)
    with dest.open('x')as f:json.dump(data,f,indent=1)
if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
