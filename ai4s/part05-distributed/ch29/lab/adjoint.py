"""Do losses on both frames. Track the actual remote contributions, not just the outputs."""
from advance import *
from strip import initial
from wire import records
def train(x,r,k,kind,log,omit=-1):
    def borrow(a):
        return Borrow.apply(sendpart(a,r,k),k,r,kind,log,omit)
    z=borrow(x)
    if k==2:return expand(x,z,r)
    y=apply(x,z,r)
    return y,apply(y,borrow(y),r)

def reference(x,g1,g2):
    def full(q):return step(t.cat((q[:1],q,q[-1:])))
    leaf=x.clone().requires_grad_()
    y=full(leaf);z=full(y)
    d=t.autograd.grad((y,z),leaf,(g1,g2))[0]
    # Symmetric linear updates. Independent check via fluxes.
    independent=edges(g1.numpy()+edges(g2.numpy()))
    assert t.equal(d,t.from_numpy(independent))
    return (y.detach(),z.detach(),d)

def demo(r,dev):
    x=t.tensor(initial(),dtype=t.float32)
    g1=t.arange(1.,11)
    g2=t.tensor([0.,0,0,0,64,0,0,0,0,0])
    refs=[a.chunk(2)[r] for a in reference(x,g1,g2)]
    results={}
    for k,kind,omit in [(1,'pair',-1),(2,'pair',-1),(1,'all',-1),(2,'all',-1),(2,'pair',0)]:
        def own(a):return a.chunk(2)[r].to(dev)
        a=own(x).requires_grad_()
        log=[]
        y,z=train(a,r,k,kind,log,omit)
        d=t.autograd.grad((y,z),a,(own(g1),own(g2)))[0]
        test=[v.detach().cpu()for v in (y,z,d)]
        gaps=[float((a-b).abs().max())for a,b in zip(test,refs)]
        if omit<0:assert max(gaps)==0
        results[f'{kind}{k}/{omit}']=dict(gap=gaps,values=[q.tolist()for q in test],wire=records(log))
    return dict(ref=[q.tolist()for q in refs],cases=results)

def run(i,n,dev,p,seed,sync):
    small=demo(i,dev)
    results={}
    h,c=32,8192
    x,_,_=data(h,c,seed)
    g1,g2,_=data(h,c,seed+1)
    inputs=[a.chunk(2)[i].to(dev) for a in (x,g1,g2)]
    def task(k,kind):
        def execute():
            x,a,b=inputs
            u=x.detach().requires_grad_()
            y,z=train(u,i,k,kind,None)
            return y.detach(),z.detach(),t.autograd.grad((y,z),u,(a,b))[0]
        return execute
    jobs={kind+str(k):task(k,kind) for k in (1,2)for kind in ('pair','all')}
    ts=clocks(jobs,sync,seed,19 if dev!='cpu' else 9,4)
    truth=[v.chunk(2)[i]for v in reference(x,g1,g2)]
    answers={k:[equal(z,v)for z,v in zip(fn(),truth)]for k,fn in jobs.items()}
    results['train']=dict(times=ts,match=answers,input=[stamp(x)for x in inputs],
        peak=measure(jobs,sync)if dev!='cpu' else {})
    return dict(demo=small,cases=results)

if __name__=='__main__':
    trial(run)
