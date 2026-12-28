"""Separate process. Numerical one-step compilation, timed clean calls, plus AOTAutograd graph evidence."""
import sys,os,json,re,hashlib
from pathlib import Path
import torch as t
from plate import *
from bench import *
from unittest.mock import patch

def train_graph(x,w,g):
    from torch._functorch.aot_autograd import aot_function
    from functorch.compile import make_boxed_func
    graphs={}
    def capture(tag):
        def callback(gm,example):
            graphs[tag]=gm.code
            return make_boxed_func(gm.forward)
        return callback
    def f(z,q):return one(z,q,g,'dynamic','slots').square().mean()
    # AOT needs explicit tensor leaves, including the plan.
    def full(z,q,*leaves):return one(z,q,Graph(*leaves),'dynamic','slots').square().mean()
    compiled=aot_function(full,fw_compiler=capture('forward'),bw_compiler=capture('backward'))
    z=x.detach().clone().requires_grad_();q=w.detach().clone().requires_grad_()
    a,b=t.autograd.grad(compiled(z,q,*g),(z,q))
    c,d=t.autograd.grad(f(z,q),(z,q))
    assert t.allclose(a,c)and t.allclose(b,d)
    return dict(graphs=graphs,errors=[float((a-c).abs().max()),float((b-d).abs().max())])
def factorial(seed,source):
    import torch._inductor.config as conf
    from torch._inductor.graph import GraphLowering
    t._dynamo.config.recompile_limit=24
    t._dynamo.config.accumulated_recompile_limit=128
    conf.compile_threads=1
    g=mesh()
    w=t.tensor(source['weights']['dynamic'],dtype=t.double)
    x=analytic()[0].view(1,-1)
    x=t.cat([x,x*.75,x*.5,x*.25])
    ref=roll(x,w,g,'dynamic','index',8,False)
    def build(fn,key):
        return t.compile(fn,fullgraph=True,dynamic=False,backend='inductor')
    jobs=step_jobs(x,w,g,'dynamic',build)
    sources={};timed={}
    def record(code):
        sources.setdefault(current,[]).append(code)
    with patch.object(GraphLowering,'save_output_code',record):
        for current,job in jobs.items():
            a=now();y=job();us=(now()-a)/1000
            err=(y-ref).abs().max().item()
            assert err<1e-9
            timed[current]=[us,err]
        current='extra'
        obs=compare_order(jobs,seed,ref)
    assert 'extra'not in sources
    return dict(graph=identity(g),seed=seed,input=digest(x),weight=digest(w),initial=timed,
              measured=obs,source=sources,aot=train_graph(x,w,g))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    t.set_num_threads(1)
    src=json.loads(Path(sys.argv[1]).read_text())
    out=factorial(src['seed'],src)
    with Path(sys.argv[2]).open('x')as f:json.dump(out,f,separators=(',',':'))
    print({k:len(v)for k,v in out['source'].items()})
