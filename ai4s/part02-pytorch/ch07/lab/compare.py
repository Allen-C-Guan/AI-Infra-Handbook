"""Does a different graph help? CPU-only, fixed semantics, not a speed claim for NPU."""
import sys,math,random,time,json,statistics,collections
import torch as t
from pathlib import Path
from workload import trace_request,params,inputs,Ledger
from tangent import residual,field_values
base=Path(__file__).resolve().parent

def ref_terms(m,z):
    x=z.detach().clone().requires_grad_(True)
    u=m(x)
    ux,us=t.autograd.grad(u.sum(),x,create_graph=True)[0].unbind(1)
    uxx=t.autograd.grad(ux.sum(),x,create_graph=True)[0][:,0]
    return [a.detach()for a in (u,ux,us,uxx)]
def path(m,x,name,observe=False):
    if name=='eager':return trace_request(m,x,observe=observe)
    m.zero_grad(set_to_none=True)
    log=Ledger(m,observe)
    with log.scope():
        log.phase='propagate'
        r=residual(m,x,name=='packed')
        log.sample()
        log.phase='loss'
        loss=r.square().mean()
        log.sample()
        log.phase='backward'
        loss.backward()
        log.sample()
    del r
    return loss.detach(),params(m),log.result() if observe else None

def trial(size):
    m,x=inputs()
    if size!=len(x):x=t.rand((size,2),dtype=t.float64,generator=t.Generator().manual_seed(715+size))
    names=['eager','separate','packed']
    ref,g,_=path(m,x,'eager')
    gold=ref_terms(m,x)
    r={}
    for k in names:
        terms=gold if k=='eager' else field_values(m,x,k=='packed')
        diff=[float((p.detach()-q).abs().max()) for p,q in zip(terms,gold)]
        y,z,_=path(m,x,k)
        y1,z1,l=path(m,x,k,True)
        delta=float((z-g).abs().max());assert delta<1e-10 and max(diff)<1e-10
        assert float((y-ref).abs())<1e-10 and float((y1-y).abs())<1e-10 and float((z1-z).abs().max())<1e-10
        with t.profiler.profile(activities=[t.profiler.ProfilerActivity.CPU])as pr:
            _,v,_=path(m,x,k)
        assert float((v-z).abs().max())<1e-10
        ops=collections.Counter(e.name for e in pr.events())
        r[k]=dict(loss=float(y),max_grad_abs=delta,four_fields=diff,peak=l['peak'],saved=l['nonparam_requests'],
                  ops={op:ops[op]for op in ['aten::mm','aten::addmm','aten::tanh_backward','aten::cat','aten::mul','aten::stack']},
                  engine_evals=sum(n for op,n in ops.items() if op.startswith('autograd::engine::evaluate_function: ')),
                  ms=[])
    gen=random.Random(714+size)
    times=10 if size<1000 else 3
    for j in range(23):
        for k in gen.sample(names,3):
            tic=time.perf_counter_ns()
            for _ in range(times):path(m,x,k)
            if j>=4:r[k]['ms'].append((time.perf_counter_ns()-tic)/1e6/times)
    for v in r.values():v['q']=statistics.quantiles(v['ms'],n=4,method='inclusive')
    return dict(size=size,block=times,methods=r)
if __name__=='__main__':
    t.set_num_threads(1)
    d=[trial(n) for n in (16,160,1600)]
    Path(sys.argv[1]).write_text(json.dumps(d,indent=1))
    for rec in d:print(rec['size'],[(k,round(v['q'][1],4),v['peak'],v['saved'])for k,v in rec['methods'].items()])
