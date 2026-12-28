"""Separate attribution hooks from steady forward/backward clocks."""
from shard import *
def payload(i,seed,rows,width,dev):
    rng=t.Generator().manual_seed(seed+i)
    return t.randint(-2,3,(rows,width),generator=rng).float().to(dev)/16
def step(model,x):
    model.zero_grad(set_to_none=True)
    y=model(x);y.sum().backward()
    return y.detach()
def expected(i,seed,rows,w):
    # With four copies of .75 I, every stage has a closed-form value and gradient.
    x=payload(i,seed,rows,w,'cpu')
    whole=sum(payload(j,seed,rows,w,'cpu').sum(0)for j in range(2))/2
    return x*.75**4, (.75**3*whole).unsqueeze(0).expand(w//2,-1)
def snapshot(events):
    result=[]
    for x in events:
        if x['at']not in ('use','after_forward','pre_backward/out','after_backward'):continue
        st=x['status']
        result.append([x['at'],x['label'],[sum(q[2])for q in st.values()],[q[3]for q in st.values()]])
    return result
def bench(i,dev,devices,seed,sync,width,rows):
    x=payload(i,seed,rows,width,dev)
    ref,g=expected(i,seed,rows,width)
    models={k:wrap(matrices([width]*5,dev),devices,k)for k in policies}
    def one(m):
        v=step(m,x)
        return v
    jobs={k:(lambda m=m:one(m)) for k,m in models.items()}
    tms=clocks(jobs,sync,seed+width+rows,13 if dev!='cpu'else 7,3)
    evidence={}
    for m in models.values():m.zero_grad(set_to_none=True)
    for k,m in models.items():
        sync();dist.barrier();sync()
        if dev!='cpu':
            t.npu.reset_peak_memory_stats()
            before=counters(dev)
        y=one(m);sync()
        peak=counters(dev)
        assert t.equal(y.cpu(),ref)
        errors=[float((param.grad.to_local().cpu()-g).abs().max())for param in m.parameters()]
        assert max(errors)<1e-5
        record=dict(y=stamp(y),error=errors)
        if dev!='cpu':
            record.update(before=before,after=peak,extra=peak['allocated_bytes'][1]-before['allocated_bytes'][0])
        del y
        m.zero_grad(set_to_none=True)
        with inspect(m)as (events,mark):
            y=m(x);mark('after_forward','run')
            y.sum().backward();mark('after_backward','run')
        record['stages']=snapshot(events)
        record['traffic']=[[q['at'],q['send'][0],q['receive'][0]]for q in events if 'send'in q]
        evidence[k]=record
        m.zero_grad(set_to_none=True)
        del y
    return dict(shape=[rows,width],times=tms,evidence=evidence)
def run(i,n,dev,path,seed,sync):
    d=mesh(dev,n)
    configs=[(256,32),(512,128)] if dev=='cpu'else [(256,32),(1024,64),(1024,1024)]
    return dict(cases={str(w)+'x'+str(r):bench(i,dev,d,seed,sync,w,r)for w,r in configs})
if __name__=='__main__':trial(run)
