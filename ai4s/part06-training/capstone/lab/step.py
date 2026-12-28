"""Full-window gradient and explicit two-segment replay for the same scalar coefficient."""
from source import *
from functools import partial
K=11/16
paths=['direct','batch','replay','compact','store','local','stale','short']
def encode(raw,dev,name):
    dtype=t.float16 if name=='compact' else t.float32
    x,y,m=raw
    # Encode the exactly representable signs and labels before the transfer.
    x=x.to(dtype).to(dev);y=y.to(dtype).to(dev);m=m.to(dev)
    u=x[:,0]
    for j in (1,2,3):u=u*x[:,j]
    return u.float(),y.float(),m

def segment(z,p,u,directions,origin,low=False):
    for direction in directions:
        z=origin+((z.float()-origin)+direction*p*u)*.5
        if low:z=z.half()
    return z
def model(z,p,u,origin,low=False):
    a=segment(z,p,u,(1,-1),origin,low)
    return segment(a,p,u,(1,1),origin,low)
def objective(y,u,target,mask,denom,origin):
    error=(y.float()-origin)/K-target
    return .5*(error.square()*mask).sum()/denom
def gradient(w,args,name,denom,origin):
    u,target,mask=args
    zero=t.full_like(u,origin)
    p=w.detach().requires_grad_()
    if name in ('replay','stale'):
        with t.no_grad():
            h=segment(zero,p,u,(1,-1),origin)
            out=segment(h,p,u,(1,1),origin)
        out.requires_grad_()
        loss=objective(out,u,target,mask,denom,origin)
        last,=t.autograd.grad(loss,out)
        start=h.detach().requires_grad_()
        changes=(1,-1)if name=='stale'else (1,1)
        tmp=segment(start,p,u,changes,origin)
        carry,g2=t.autograd.grad(tmp,(start,p),last)
        first=segment(zero,p,u,(1,-1),origin)
        g1,=t.autograd.grad(first,p,carry)
        g=g1+g2
    else:
        y=model(zero,p,u,origin,name=='store')
        loss=objective(y,u,target,mask,denom,origin)
        g,=t.autograd.grad(loss,p)
    return loss.detach(),g
def validate(w,held,name,origin,reference):
    zero=t.full_like(held,origin)
    short=segment(zero,w,held,(1,),origin,name=='store')
    tail=segment(short,w,held,(-1,1,1),origin,name=='store')
    return t.stack([((short.float()-origin)*2-held*reference).abs().max(),
                    ((tail.float()-origin)/K-held*reference).abs().max()])
def cycle(data,keys,held,dev,name,n,origin,cols,mark=None):
    raw=fetch(data,keys,'direct'if name=='direct'else 'batch')
    if mark:mark('read')
    args=encode(raw,dev,name)
    if mark:mark('transfer')
    # Every sample key in the cohort has a fixed mask version. Count the actual local rows.
    valid=t.tensor(int(raw[-1].sum()),device=dev,dtype=t.int64)
    local=valid.clone()
    dist.all_reduce(valid)
    denom=local*2 if name=='local'else valid
    if mark:mark('mass')
    loss,g=gradient(cols,args,name,denom,origin)
    if mark:mark('gradient')
    part=g.clone()
    dist.all_reduce(g)
    new=cols-g/2
    if mark:mark('update')
    # Independently held-out ideal coefficient. Both horizons must qualify.
    metrics=validate(new,held,name,origin,-1/64)
    dist.all_reduce(metrics,op=dist.ReduceOp.MAX)
    levels=metrics.cpu().tolist()
    if mark:mark('accept')
    return new,levels,(loss,part,g,valid)
def solve(data,keys,held,dev,name,n,origin,limit,detail=False):
    w=t.zeros((),device=dev)
    history=[];first=0;near=0
    for j in range(limit):
        w,v,probe=cycle(data,keys,held,dev,name,n,origin,w)
        if detail:
            loss,part,g,valid=probe
            history.append(dict(step=j+1,loss=loss.item(),part=part.item(),sum=g.item(),
                parameter=w.item(),mass=valid.item(),error=v))
        if v[0]<=.004 and not near:near=j+1
        if v[0]<=.004 and v[1]<=.001 and not first:first=j+1
        if not detail and (near if name=='short'else first):break
    return dict(near=near,first=first,done=j+1,final=v,events=history)
