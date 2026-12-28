"""A parameter before the distributed region, and two periodic faces sharing a peer."""
from layer import *
def before(p,values):
    x,y,m,w=values
    beta=t.tensor(.75,dtype=x.dtype,requires_grad=True)
    w=w.detach().requires_grad_()
    z=beta*x
    for j in range(p.n):
        lr=horizontal(z);ud=vertical(z);f=spectral(z,p.k)
        z=t.tanh(w[0]*z+w[1]*lr+w[2]*ud+w[3]*f)
    loss=.5*(m*(z-y).square()).sum()/m.sum()
    a,g=t.autograd.grad(loss,(beta,w))
    return z.detach(),loss.detach(),a,g
def run(i,n,dev,path,seed,sync):
    assert dev=='cpu'
    p=Case(9,12,3,3,4)
    data=field(p,0)
    host=before(p,data)
    model=Layer(p,data,i,dev)
    x,y,m=model.data
    report={}
    for cut in [False,True]:
        beta=t.tensor(.75,requires_grad=True)
        w=model.weight.detach().requires_grad_()
        start=beta*x
        if cut:start=start.detach()
        z=model.row(start)
        for _ in range(p.n):
            z=model.unit(z,start,w,'stay','compact',True,False,model.dense)
        out=model.row(z,True)
        loss=.5*(m*(out-y).square()).sum()*model.constant
        a,g=t.autograd.grad(loss,(beta,w),allow_unused=True)
        assert (a is None)==cut
        v=t.cat([loss.detach().reshape(1),g] + ([] if cut else [a.reshape(1)]))
        dist.all_reduce(v)
        compare([out,v[0],v[1:5]],[p.part(host[0],i),host[1],host[3]])
        if not cut:assert abs(float(v[5])-float(host[2]))<1e-6
        report['cut'if cut else 'full']=dict(y=stamp(out),loss=float(v[0]),dw=v[1:5].tolist(),
            dbeta=None if cut else float(v[5]))
    assert report['full']['y']==report['cut']['y'] and report['full']['dw']==report['cut']['dw']
    assert abs(float(host[2]))>1e-5
    peer={(i-1)%2:'left',(i+1)%2:'right'}
    assert len(peer)==1
    return dict(reference=[float(host[1]),float(host[2]),host[3].tolist()],paths=report,
        face_keys=[[int((i-1)%2),'left'],[int((i+1)%2),'right']],collapsed=list(peer.values()))
if __name__=='__main__':trial(run)
