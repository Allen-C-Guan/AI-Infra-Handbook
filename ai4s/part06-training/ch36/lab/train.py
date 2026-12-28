"""An orthogonal calibration layer. Branch on rejected precision before a parameter update."""
from world import *
paths=['float','store','amp','bf16','retry','late','route']
def fixture(seed,base,size=64):
    x=t.ones(1,1)
    while len(x)<size:
        top=t.cat([x,x],dim=1)
        x=t.cat([top,t.cat([x,-x],dim=1)],dim=0)
    x=x/8
    seq=t.Generator().manual_seed(seed)
    target=t.randint(-8,9,(size,32),generator=seq).float()/128
    weights=t.randint(-2,3,(size,32),generator=seq).float()/512
    return x,weights,target,t.full_like(target,float(base))
def projection(x,w,mode):
    if mode=='float':return x@w
    dtype=t.bfloat16 if mode=='bf16'else t.float16
    with t.autocast(x.device.type,dtype=dtype):
        return x@w
def forward(x,w,start,mode):
    if mode=="route":mode="float" if bool(start.abs().amax()>=1)else "store"
    v=projection(x,w,mode)
    low=mode in ('store','retry','late')
    y=start.half() if low else start
    inc=v/8 if low else v.float()/8
    for j in range(8):y=y+inc
    if mode in ('retry','late'):
        # Compare actual total displacement with the sum of the intended increments.
        reject=bool(((y.float()-start)-v.float()).abs().amax()>1/2048)
        if reject:
            if mode=='retry':
                # Drop the provisional result and graph. No side effects in this synthetic trial.
                del y,inc,v
                y=start
                delta=projection(x,w,'float')/8
                for j in range(8):y=y+delta
            else:y=y.float()
    else:reject=False
    return y.float()-start,reject
def train(data,path,steps,detail):
    x,w0,target,start=data
    w=w0.detach().clone().requires_grad_()
    records=[]
    rejects=0
    last=0
    for j in range(steps):
        z,flag=forward(x,w,start,path)
        rejects+=int(flag)
        diff=z-target
        loss=diff.square().sum()/2
        dw,=t.autograd.grad(loss,w)
        if detail:
            ideal=x.double()@w.detach().double() if x.device.type=='cpu'else cpu(x)@cpu(w)
            ref=cpu(x).T@(ideal-cpu(target))
            records.append(dict(index=j,before=stamp(w),gradient=stamp(dw),actual=loss.item(),
              exact=.5*float((ideal-cpu(target)).square().sum()),residual=float(diff.detach().abs().max()),
              expected_residual=error(ideal,target),gap=error(z,ideal),grad_gap=error(dw,ref),rejected=flag))
        w=(w.detach()-.5*dw).requires_grad_()
        # A delivered update must pass a separate validation on the same input in FP32.
        with t.no_grad():err=((x@w)-target).abs().amax()
        last=err
        if detail:records[-1].update(validated=err.item(),after=stamp(w))
    return w.detach(),last,rejects,records
def until(data,path,limit,tolerance):
    x,w0,target,start=data
    w=w0.detach().clone().requires_grad_()
    retries=0
    for j in range(limit):
        z,flag=forward(x,w,start,path)
        retries+=int(flag)
        dw,=t.autograd.grad((z-target).square().sum()/2,w)
        w=(w.detach()-.5*dw).requires_grad_()
        with t.no_grad():err=((x@w)-target).abs().amax()
        if err.item()<=tolerance:return j+1,err.item(),retries
    return 0,err.item(),retries
def solve(dev,seed,base,quick):
    limit=12;tolerance=.001
    data=tuple(x.to(dev)for x in fixture(seed,base))
    evidence={}
    for k in paths:
        w,err,reject,history=train(data,k,limit,True)
        first=next((r['index']+1 for r in history if r['validated']<=tolerance),0)
        hit=until(data,k,limit,tolerance)
        assert hit[0]==first
        if k=='retry' and base:assert reject>0
        if k in ('amp','float','retry'):assert first
        fn=lambda:train(data,k,1,False)
        if dev!='cpu':
            sync(dev);t.npu.reset_peak_memory_stats()
            initial=t.npu.memory_allocated()
            out=fn();sync(dev)
            peak=t.npu.max_memory_allocated()-initial;del out
        else:peak=None
        evidence[k]=dict(history=history,first=first,retries=reject,hit=hit,extra=peak)
    single={k:(lambda k=k:train(data,k,1,False))for k in paths}
    jobs={k:(lambda k=k:until(data,k,limit,tolerance))for k in paths}
    return dict(base=base,tolerance=tolerance,limit=limit,evidence=evidence,
        single=timed(single,dev,seed,1 if quick else 3,1 if quick else 11),
        delivery=timed(jobs,dev,seed+base,1,1 if quick else 7))
def run(dev,seed,quick=False):
    return {str(b):solve(dev,seed,b,quick)for b in (0,128)}
if __name__=='__main__':save(sys.argv[1],run(select('--npu'in sys.argv),int(sys.argv[2]),'--quick'in sys.argv))
