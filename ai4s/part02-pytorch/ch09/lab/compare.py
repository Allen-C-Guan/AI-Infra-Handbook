"""Paired CPU requests. Include layout preparation, value permutation, backward and restoration."""
import torch as t
from pathlib import Path
import random,time,platform,sys,json,statistics,math
from pressure import pattern
from edges import direct,prepare
from sampled import aggregated

def setup(dynamic):
    n=1024;k=8;c=16;frames=[]
    x,i,j,w,g,p=pattern(n,k,c)
    rng=t.Generator().manual_seed(991)
    order=t.randperm(len(i),generator=rng)
    for step in range(4):
        shift=step if dynamic else 0
        src=(i[order]+shift*13)%n
        dst=j[order]
        weight=(w.roll(step)[order]+step).requires_grad_()
        frames.append((x.clone().requires_grad_(),src,dst,weight,g.roll(step,0)))
    return frames

def forward(args,method,plan):
    x,i,j,w,g=args;n=len(g)
    if method=='list':return direct(x,i,j,w,n)
    if method in ('rebuild','custom_build'):plan=prepare(i,j,len(x),n)
    if method in ('custom_build','custom_keep'):return aggregated(x,w,plan)
    if method in ('reuse','rebuild'):
        return t.sparse.mm(plan.coo(w).to_sparse_csr(),x)
    if method=='ordered':
        # The producer supplies receiver-major unique pairs *and* correspondingly ordered features.
        return t.sparse.mm(t.sparse_coo_tensor(t.stack([j,i]),w,(n,len(x)),is_coalesced=True).to_sparse_csr(),x)
    raise ValueError(method)
def steps(frames,method):
    ans=[]
    plan=prepare(frames[0][1],frames[0][2],len(frames[0][0]),len(frames[0][4]))if method in ('reuse','custom_keep')else None
    for a in frames:
        x,i,j,w,g=a
        y=forward(a,method,plan)
        dx,dw=t.autograd.grad(y,(x,w),g)
        ans.append((y.detach(),dx,dw))
    return ans
def same(actual,expected):
    return all(t.equal(v,r)for one,two in zip(actual,expected)for v,r in zip(one,two))

def trial(dynamic,seed):
    frames=setup(dynamic)
    expected=steps(frames,'list')
    stale=steps(frames,'reuse')
    assert same(stale,expected)!=dynamic
    errors=[sum(int((v!=r).sum())for v,r in zip(one,two))for one,two in zip(stale,expected)]
    # This separate idealized producer path is timed only after reordering. Require no duplicates.
    ordered=[];inv=[]
    for x,i,j,w,g in frames:
        key=j*len(x)+i
        p=key.argsort(stable=True)
        assert (key[p].diff()>0).all()
        ordered.append((x,i[p],j[p],w.detach()[p].requires_grad_(),g))
        inv.append(p.argsort())
    methods=['list','rebuild','ordered','custom_build']+([]if dynamic else ['reuse','custom_keep'])
    def once(name):
        t0=time.perf_counter_ns()
        answers=steps(ordered if name=='ordered'else frames,name)
        us=(time.perf_counter_ns()-t0)/1000
        if name=='ordered':
            answers=[(y,dx,dw[p])for (y,dx,dw),p in zip(answers,inv)]
        assert same(answers,expected)
        return us
    rnd=random.Random(seed)
    order=methods.copy();rnd.shuffle(order);first={k:once(k) for k in order}
    for _ in range(3):
        rnd.shuffle(order)
        for k in order:once(k)
    logs={k:[]for k in methods};schedule=[]
    for _ in range(21):
        rnd.shuffle(order);schedule.append(order.copy())
        for k in order:logs[k].append(once(k))
    return dict(dynamic=dynamic,stale_errors=errors,first=first,first_order=list(first),
                raw_us=logs,order=schedule,median={k:statistics.median(v)for k,v in logs.items()},
                diff={k:statistics.median([a-b for a,b in zip(logs['list'],v)])for k,v in logs.items()})
def main(out,seed):
    t.set_num_threads(1)
    logs=[trial(dynamic,seed+int(dynamic))for dynamic in (False,True)]
    info=dict(seed=seed,n=1024,k=8,c=16,steps=4,threads=t.get_num_threads(),torch=t.__version__,
              arch=platform.machine(),warm=3,trials=logs)
    with out.open('x')as f:json.dump(info,f,indent=1)
    for q in logs:print(q['median'],q['stale_errors'])
if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
