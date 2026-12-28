"""Signed grid residuals, local autograd, collective gradients and actual optimization steps."""
from letters import *
def rows():
    return [[256,1,-256,1],[256,-256,1,1],[256,1,1,-256],
            [4096,1,-4096,1],[4096,-4096,1,1],[4096,1,1,-4096],
            [257,0,-256,0],[4097,0,-4096,0]]
def totals(local,method,kind):
    a=local.to(kind)
    if method=='ar':
        u=a.clone()
        dist.all_reduce(u)
    else:u=allrows(parts(a),4)
    return u.float()

def run(i,n,dev,p,seed,sync):
    initial=t.tensor(rows(),dtype=t.float32).T.contiguous()
    weights=t.tensor([1,2,1,4],dtype=t.float32)
    target=initial/weights[:,None]
    exact=initial.double().sum(0)
    mean=exact/weights.sum().item()
    goal=target[i].to(dev)
    def fit(name,method,kind,weighted=True,residual=False):
        theta=t.zeros(8,device=dev,dtype=t.float32)
        tail=t.zeros_like(theta)
        trace=[]
        for j in range(12):
            old=theta.detach().requires_grad_()
            value=.5*(old-goal).square().sum()*(float(weights[i]) if weighted else 1.)
            grad=t.autograd.grad(value,old)[0]
            arg=grad+tail if residual else grad
            out=totals(arg,method,kind)
            if residual:tail=arg-arg.to(kind).float()
            theta=theta-.5*out/(8 if weighted else 4)
            sync()
            saved=theta.cpu().double()
            trace.append(dict(before=old.tolist(),local=grad.tolist(),sent=arg.to(kind).float().tolist(),
                reduced=out.tolist(),next=theta.tolist(),remaining=tail.tolist(),
                rmse=float((saved-mean).square().mean().sqrt()),
                excess=float(.5*(saved-mean).square().sum())))
        return trace
    sums={};paths={}
    for dtype,label in ((t.float32,'fp32'),(t.float16,'fp16'),(t.bfloat16,'bf16')):
        rounded=initial.to(dtype)
        sums[label]=dict(cast=rounded.double().sum(0).tolist())
        for method in ('ar','pair'):
            x=initial[i].to(dev)
            sums[label][method]=[totals(x,method,dtype).tolist()for _ in range(6)]
            key=label+'/'+method
            paths[key]=fit(key,method,dtype)
        if dtype!=t.float32:paths[label+'/feedback']=fit(label,'ar',dtype,residual=True)
    paths['unweighted']=fit('unweighted','ar',t.float32,weighted=False)
    assert t.allclose(t.tensor(paths['fp32/ar'][-1]['next']).double(),mean*(1-2**-12),atol=.0002,rtol=0)
    return dict(data=rows(),weights=weights.tolist(),target=target.tolist(),mean=mean.tolist(),
        exact=exact.tolist(),sums=sums,updates=paths)
if __name__=='__main__':trial(run)
