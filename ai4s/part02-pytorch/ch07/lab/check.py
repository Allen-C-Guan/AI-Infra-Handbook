"""Run the reproducible lab, reusing no model or result from the previous edition."""
import argparse,collections,contextlib,hashlib,json,sys,math,platform,random,statistics,time
from pathlib import Path
import torch as t
from workload import inputs,trace_request,Ledger
from engine import small
base=Path(__file__).resolve().parent

def close(a,b):
    t.testing.assert_close(a,b,atol=1e-11,rtol=1e-11)

def file(p,d):
    p.write_text(json.dumps(d,ensure_ascii=False,indent=1))

def micro():
    # One backing allocation, three saved uses, two nonzero offsets.
    x=t.arange(12,dtype=t.double,requires_grad=True)
    book=Ledger(t.nn.Identity(),True)
    with book.scope():
        book.phase='forward'
        y=x[:4].square().sum()+x[4:8].square().sum()+x[8:].square().sum()
        book.sample()
        book.phase='backward';y.backward();book.sample()
    d=book.result();assert d['peak']==96 and d['nonparam_requests']==3
    close(x.grad,2*x)
    return d

def directional(m,z,g,wrong):
    # Evaluate the scalar through the intact program at both ends.
    rng=t.Generator().manual_seed(708)
    results=[]
    flat=t.nn.utils.parameters_to_vector(m.parameters()).detach().clone()
    original=[p.detach().clone() for p in m.parameters()]
    def load(v):
        with t.no_grad():
            index=0
            for p in m.parameters():
                p.copy_(v[index:index+p.numel()].reshape_as(p));index+=p.numel()
    for j in range(4):
        u=t.randn(flat.shape,dtype=t.double,generator=rng)
        if j>0:
            which=[0,2,4][j-1]
            offset=sum(q.numel()for q in original[:which]);size=original[which].numel()
            u[:offset]=0;u[offset+size:]=0
        u=u/u.norm()
        fd=[]
        for eps in [1e-3,1e-5,1e-7]:
            load(flat+eps*u);a=float(trace_request(m,z)[0])
            load(flat-eps*u);b=float(trace_request(m,z)[0])
            fd.append((a-b)/(2*eps))
        row=dict(index=j,reference=float(u@g),wrong=float(u@wrong),fd=fd)
        assert abs(row['reference']-fd[1])<1e-7
        results.append(row)
    load(flat);assert abs(results[0]['wrong']-results[0]['reference'])>1e-4
    return results

def profile(m,z,mode,policy,expected):
    with t.profiler.profile(activities=[t.profiler.ProfilerActivity.CPU]) as pr:
        loss,g,_=trace_request(m,z,mode,policy,profile=True)
    close(g,expected)
    counts=collections.defaultdict(collections.Counter);chain={}
    for x in pr.events():
        names=[x.name];d=x.cpu_parent
        while d:
            names.append(d.name);d=d.cpu_parent
        scope=next((v for v in names if v.startswith('book/')),None)
        if scope is None or x.name.startswith('book/'):continue
        counts[scope[5:]][x.name]+=1
        if x.name=='aten::tanh_backward':
            chain.setdefault(scope[5:],names)
    return dict(counts=counts,stacks=chain)

def audit(m,z,out):
    reference={}
    trials=[('regression','full')]+[('residual',kind)for kind in ['full','cut','immediate','deferred','mean_of_means']]
    meta={};detail={};cases={};profiles={}
    for mode,policy in trials:
        key='regression' if mode=='regression' else policy
        loss,grad,_=trace_request(m,z,mode,policy)
        controlled,g,report=trace_request(m,z,mode,policy,observe=True)
        close(loss,controlled);close(grad,g)
        if policy=='full':reference[mode]=grad.clone()
        gold=reference[mode]
        err=grad-gold
        cases[key]=dict(loss=loss.item(),error_max=float(err.abs().max()),
                        relative=float(err.norm()/gold.norm()),
                        gradient_sha256=hashlib.sha256(grad.numpy().tobytes()).hexdigest())
        if policy in ('immediate','deferred'):close(grad,gold)
        if policy in ('cut','mean_of_means'):assert cases[key]['relative']>.09
        if policy=='cut':bad=grad
        if key in ('regression','full','cut','immediate','deferred'):
            profiles[key]=profile(m,z,mode,policy,grad)
        if key in ('regression','full','cut','immediate','deferred'):
            detail[key]=report['events']
        n=report['nonparam_requests']
        pack=[e for e in report['events']if e['kind']=='pack' and not e['parameter']]
        assert len(pack)==n
        ids=report['peak_tickets']
        active=[v for v in pack if v['ticket'] in ids]
        distinct={v['storage']:v['storage_bytes']for v in active}
        assert sum(distinct.values())==report['peak']
        meta[key]={k:v for k,v in report.items() if k!='events'}
        meta[key].update(live_tickets=len(ids),live_storages=len(distinct),
                         live_shapes=sorted(collections.Counter(distinct.values()).items()),
                         nominal=sum(v['logical']for v in active),all_save_bytes=sum(v['logical']for v in pack))
    assert cases['cut']['loss']==cases['full']['loss']
    dirs=directional(m,z,reference['residual'],bad)
    file(out/'events.json',detail);file(out/'operators.json',profiles)
    return dict(memory=meta,correctness=cases,directions=dirs)

def bench(m,z,rounds=19):
    cases=['full','immediate','deferred'];generator=random.Random(711)
    for _ in range(5):
        for c in cases:trace_request(m,z,policy=c)
    times={k:[] for k in cases};orders=[]
    for j in range(rounds):
        order=generator.sample(cases,len(cases));orders.append(order)
        for c in order:
            a=time.perf_counter_ns()
            for _ in range(10):
                trace_request(m,z,policy=c)
            times[c].append((time.perf_counter_ns()-a)/1e7)
    return dict(orders=orders,raw_ms=times,quartiles={k:statistics.quantiles(v,n=4,method='inclusive')for k,v in times.items()})

def main():
    cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path,default=base/'runs/latest')
    cli.add_argument('--no-time',action='store_true')
    args=cli.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    t.set_num_threads(1)
    model,z=inputs()
    assert sum(p.numel()for p in model.parameters())==721
    tiny=small();tiny['views']=micro();file(out/'engine.json',tiny)
    d=audit(model,z,out)
    file(out/'summary.json',dict(version=t.__version__,rev=t.version.git_version,arch=platform.machine(),python=sys.version.split()[0],**d))
    if not args.no_time:
        clock=bench(model,z);file(out/'timing.json',clock);print(clock['quartiles'])
    print('PASS',[(k,v['peak'],v['nonparam_requests'])for k,v in d['memory'].items()])
if __name__=='__main__':main()
