"""Fit two edge functions from scratch, keep a trajectory out, then re-open it for acceptance."""
from plate import *
from time import perf_counter_ns as now
from torch.utils.checkpoint import checkpoint
def data(seed):
    rng=t.Generator().manual_seed(seed)
    x=.5+.3*t.randn((12,6,8),dtype=t.double,generator=rng)
    y=array_step(x,array_context())
    theta=t.tensor([.44,-.33,.24],dtype=t.double)+t.randn(3,dtype=t.double,generator=rng)*.04
    return x.flatten(1),y.flatten(1),theta
def train(seed,kind,base,path,steps=32):
    x,y,start=data(seed)
    w=t.nn.Parameter(start[:2 if kind=='static'else 3].clone())
    opt=t.optim.Adam([w],lr=.044,foreach=False)
    rows=[]
    a=now()
    for j in range(steps):
        opt.zero_grad(set_to_none=True)
        z=one(x,w,base,kind,path)
        loss=10000*(z-y).square().mean()
        loss.backward()
        before=w.detach().tolist()
        grad=w.grad.tolist()
        opt.step()
        rows.append(dict(i=j+1,before=before,loss=loss.item(),grad=grad,after=w.detach().tolist()))
    return w.detach().clone(),dict(input=digest(x),target=digest(y),us=(now()-a)/1000,rows=rows,weight=digest(w))
def check_feedback(initial,w,g,kind,path,cache,freeze=False,recompute=False):
    x=initial.detach().clone().requires_grad_()
    a=w.detach().clone().requires_grad_()
    def fn(y,b):return roll(y,b,g,kind,path,8,cache,freeze)
    z=checkpoint(fn,x,a,use_reentrant=False)if recompute else fn(x,a)
    probe=t.linspace(-1.,1.,z[-1].numel(),device=x.device,dtype=x.dtype).reshape_as(z[-1])
    loss=(z[-1]*probe).sum()+z[2].square().mean()
    dx,dw=t.autograd.grad(loss,(x,a))
    return tuple(v.detach()for v in (z,dx,dw))
def compare(run,base):
    return [(x.cpu().double()-y.cpu().double()).abs().max().item()for x,y in zip(run,base)]
def probe_hold(seed,weights,g):
    x=analytic()[0].view(1,-1)
    val=analytic()[1:].reshape(32,1,-1)
    # Held-out higher frequency for sensitivity. No tuning after this observation.
    x2=analytic(order=2,amplitude=-.55)
    extra={}
    for kind,w in weights.items():
        per={}
        model=roll(x,w,g,kind,'index',32,False)
        for path in ('index','slots','segment'):
            pred=roll(x,w,g,kind,path,32)
            err=summary(pred,x,val,g)
            err['same']=(pred-model).abs().amax((1,2)).tolist()
            u=flux(x,w,g,kind,static_gain(w,g,kind))
            err['balance']=float((u+(-u)).abs().max())
            if kind!='native':
                ref=check_feedback(x,w,g,kind,'index',False)
                actual=check_feedback(x,w,g,kind,path,True)
                err['feedback']=compare(actual,ref)
                err['grad']=actual[-1].tolist()
                if path=='slots':
                    err['recompute']=compare(check_feedback(x,w,g,kind,path,True,recompute=True),ref)
                    err['input_grad']=actual[1].reshape(-1).tolist()
            per[path]=err
        y=roll(x2[0].view(1,-1),w,g,kind,'slots',32)
        extra[kind]=dict(cases=per,extra=summary(y,x2[0].view(1,-1),x2[1:].reshape_as(y),g))
    y=weights['dynamic']
    ref=check_feedback(x,y,g,'dynamic','index',False)
    frozen=check_feedback(x,y,g,'dynamic','index',True,True)
    w=roll(x,y,g,'dynamic','slots',32,True,True)
    diff=(w-roll(x,y,g,'dynamic','index',32,False)).abs().amax((1,2)).tolist()
    # Detaching a static table gives the right output and loses the parameter path.
    a=weights['static'].clone().requires_grad_()
    z=one(x.requires_grad_(),a,g,'static','slots',static_gain(a,g,'static').detach())
    detached=t.autograd.grad(z.sum(),a,allow_unused=True)[0]
    assert detached is None
    return dict(tracks=extra,wrong=dict(errors=diff,feedback=compare(frozen,ref),
                true_grad=ref[-1].tolist(),stale_grad=frozen[-1].tolist(),lost=detached is None))
def prepare(seed):
    g=mesh();weights={'native':None};logs={}
    for kind in ('static','dynamic'):
        rows={}
        for path in ('index','slots','segment'):
            w,report=train(seed,kind,g,path)
            if path=='index':weights[kind]=w
            report['difference']=(weights[kind]-w).abs().max().item()
            rows[path]=report
        logs[kind]=rows
    answer=probe_hold(seed,weights,g)
    ans=analytic()
    return dict(seed=seed,graph=identity(g),holdout=digest(ans),timesteps=DT,
        load=float(((DT/g.inv).reciprocal()*DT*1.2*t.zeros_like(g.inv).index_add_(0,g.dst,t.cat((g.geom,g.geom)))).max()),
        widths=[q[1].tolist()for q in factors()],initial=ans[0].tolist(),exact=ans[-1].tolist(),
        refinement=refine(),weights={k:v.tolist() for k,v in weights.items()if v is not None},train=logs,**answer)
if __name__=='__main__':
    import sys
    t.set_num_threads(1)
    r=prepare(int(sys.argv[1]))
    with open(sys.argv[2],'x')as f:json.dump(r,f,separators=(',',':'))
    print(r['weights'],r['wrong']['feedback'],[(k,v['cases']['index']['max_error'])for k,v in r['tracks'].items()])
