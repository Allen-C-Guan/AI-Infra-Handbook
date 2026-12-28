"""Feature pairs have a quadratic axis. All materialized inputs are prebuilt outside steady-state timing."""
from plans import *
from contextlib import nullcontext
from world import trial,dist,dt,measure,clocks
from torch.nn.parallel import DistributedDataParallel as DDP
step_size=.35
initial=.25
answer=1.25
threshold=.01
iterations=10
def samples(plan,seed):
    rng=t.Generator().manual_seed(seed)
    entries=[];mass=0;moment=0.
    for i,n in enumerate(plan['lengths']):
        x=t.randint(1,8,(n,16),generator=rng).float()/8
        a=1+(t.arange(n)+i)%4
        a[(t.arange(n)+i)%17==0]=0
        # Independent O(L) oracle: dot against the mean, never construct a square array.
        f=x.double()@x.double().mean(0)/4
        y=answer*f
        entries.append((x,y.float(),a.float()))
        mass+=int(a.sum());moment+=float((a*f.square()).sum())
    return entries,mass,moment/mass
def pack_group(group,data,dev):
    ids=group['ids'];n=group['width'];b=len(ids)
    x=t.zeros((b,n,16));y=t.zeros((b,n));a=t.zeros((b,n));mask=t.zeros((b,n),dtype=t.bool)
    for j,i in enumerate(ids):
        f,target,m=data[i];s=len(f)
        x[j,:s]=f;y[j,:s]=target;a[j,:s]=m;mask[j,:s]=True
    return tuple(v.to(dev)for v in (x,y,a,mask))
def core(v,x,y,a,mask):
    # A masked row may still be an input. Only shape padding is removed from the keys.
    pair=t.bmm(x*v,x.transpose(1,2))
    read=pair.sum(2)/(4*mask.sum(1,keepdim=True))
    return ((read-y).square()*a).sum()*.5
class Model(t.nn.Module):
    def __init__(self,dev):
        super().__init__()
        self.gain=t.nn.Parameter(t.tensor(initial,device=dev))
    def forward(self,*features):return core(self.gain,*features)
def reference(slope):
    theta=initial
    rows=[]
    for _ in range(iterations):
        grad=slope*(theta-answer)
        theta-=step_size*grad
        rows.append([grad,theta,.5*slope*(theta-answer)**2])
    return rows
def first_hit(curve):
    return next(k+1 for k,row in enumerate(curve)if row[2]<=threshold)
def fixture(plan,seed):
    data,total,slope=samples(plan,seed)
    ref=reference(slope)
    return dict(seed=seed,mass=total,slope=slope,truth=ref,hit=first_hit(ref),
       keys=[dict(key=i,size=len(x),weight=int(a.sum()),valid=int((a>0).sum()),sha=stamp(x)['sha'])for i,(x,y,a)in enumerate(data)])
def single(seed):
    t.set_num_threads(1)
    plan=task(seed)
    meta=fixture(plan,seed)
    data,total,slope=samples(plan,seed)
    tests={}
    for mode,q in plan['plans'].items():
        model=Model('cpu')
        for piece in sum(q['ranks'],[]):
            batch=pack_group(piece,data,'cpu')
            (model(*batch)/total).backward()
        grad=float(model.gain.grad)
        assert near(grad,meta['truth'][0][0])
        tests[mode]=dict(gradient=grad,next=initial-step_size*grad)
    return dict(meta=meta,tests=tests)

def prepare(plan,mode,data,dev,i):
    groups=plan['plans'][mode]['ranks'][i]
    assert groups
    tensors=[pack_group(z,data,dev) for z in groups]
    return tensors,sum(int(data[k][2].sum())for q in groups for k in q['ids'])
def run(i,n,dev,path,seed,sync):
    plan=task(seed);meta=fixture(plan,seed);data,_,slope=samples(plan,seed)
    model=DDP(Model(dev),broadcast_buffers=False)
    v=model.module.gain
    ready={};summary={}
    for mode in policies:
        shapes,local=prepare(plan,mode,data,dev,i)
        denom=t.tensor([local],device=dev,dtype=t.int64)
        dist.all_reduce(denom)
        assert int(denom)==meta['mass']
        ready[mode]=(shapes,2./float(denom))
        summary[mode]=dict(local=local,total=int(denom),shapes=[list(a[0].shape)for a in shapes],
           bytes=sum(z.numel()*z.element_size()for a in shapes for z in a))
    def sequence(mode,steps=iterations,trace=False,repack=False):
        pieces,multiplier=ready[mode]
        out=[]
        with t.no_grad():v.fill_(initial)
        for j in range(steps):
            if repack:
                pieces,local=prepare(plan,mode,data,dev,i)
                denom=t.tensor([local],device=dev,dtype=t.int64)
                dist.all_reduce(denom)
                multiplier=2./denom.float().sum()
            model.zero_grad(set_to_none=True)
            for k,x in enumerate(pieces):
                with (model.no_sync() if k+1<len(pieces)else nullcontext()):
                    (model(*x)*multiplier).backward()
            with t.no_grad():v.add_(v.grad,alpha=-step_size)
            if trace:out.append([v.grad.item(),v.item(),.5*slope*(v.item()-answer)**2])
        return out if trace else v.detach()
    ref=meta['truth']
    for mode in policies:
        vals=sequence(mode,trace=True)
        assert all(near(x,y)for a,b in zip(vals,ref,strict=True)for x,y in zip(a,b,strict=True)),(mode,vals,ref)
        assert first_hit(vals)==meta['hit']
        summary[mode]['updates']=vals
    cases={}
    for name,count in [('first',1),('quality',meta['hit']),('ten',iterations),('repack',meta['hit'])]:
        jobs={k:lambda k=k:sequence(k,count,repack=name=='repack')for k in policies}
        z=clocks(jobs,sync,seed+count,11 if dev!='cpu'else 7,3)
        for k,fn in jobs.items():
            assert near(fn().item(),ref[count-1][1])
        peaks={}
        if dev!='cpu':
            for method,fn in jobs.items():
                v.grad=None
                peaks.update(measure({method:fn},sync))
        cases[name]=dict(steps=count,times=z,peak=peaks)
    return dict(cases=cases,summary=summary,meta=meta)
if __name__=='__main__':
    if sys.argv[1]=='single':save(sys.argv[3],single(int(sys.argv[2])))
    else:trial(run)
