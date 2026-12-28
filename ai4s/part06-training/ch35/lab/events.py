"""A four-position witness for a numerically different replay with matching metadata."""
from world import *
from torch.utils.checkpoint import checkpoint,CheckpointError
from contextlib import contextmanager

def case(dev,mode,early=True):
    ids=[t.tensor(v,device=dev)for v in ([1,0,3,2],[2,3,0,1])]
    path=[0]
    x=t.tensor([1.,-1.,2.,-2.],device=dev,requires_grad=True)
    w=t.tensor(0.5,device=dev,requires_grad=True)
    log=[]
    @contextmanager
    def phase(s):
        log.append(s+' enter')
        try:yield
        finally:log.append(s+' exit')
    def body(a,b,k):
        i=path[0]if mode in ('stale','shape')else k
        j=ids[i]
        log.append('graph '+str(i))
        if mode=='shape'and i==1:j=j[:1]
        dx=a-a[j]
        y=b*dx.square()
        log.append('tail')
        return y
    if mode=='plain':y=body(x,w,0)
    else:y=checkpoint(body,x,w,0,use_reentrant=False,early_stop=early,preserve_rng_state=False,
        context_fn=lambda:(phase('original'),phase('replay')))
    path[0]=1
    before=y.detach().cpu().tolist()
    try:gx,gw=t.autograd.grad(y.sum(),(x,w))
    except CheckpointError as err:
        if mode!='shape':raise
        return dict(log=log,y=before,error=str(err)[:800])
    return dict(log=log,y=before,x=gx.cpu().tolist(),w=gw.item())
def rng(dev,preserve,external,seed):
    # Two streams of randomness: the default generator and an application-owned generator.
    t.manual_seed(seed)
    if dev!='cpu':t.npu.manual_seed(seed)
    rng=t.Generator().manual_seed(seed+18) if external else None
    masks=[]
    x=t.linspace(.0625,1,16).to(dev).requires_grad_()
    def body(x):
        if external:u=t.rand(16,generator=rng).to(dev)
        else:u=t.rand_like(x)
        masks.append(stamp(u))
        return x*u
    y=checkpoint(body,x,use_reentrant=False,preserve_rng_state=preserve)
    dx,=t.autograd.grad(y.sum(),x)
    assert len(masks)==2 and stamp(dx)==masks[-1]
    return dict(y=stamp(y),masks=masks,gradient=stamp(dx))
def run(dev,seed):
    v={k:case(dev,k)for k in ['plain','stable','stale','shape']}
    v['complete']=case(dev,'stable',False)
    for k in v:assert v[k]['y']==[2,2,8,8]
    assert v['plain']['x']==v['stable']['x']==v['complete']['x']==[4,-4,8,-8]
    assert v['stale']['w']==4 and v['plain']['w']==40 and 'error'in v['shape']
    r={kind:[rng(dev,p,kind=='external',seed)for p in (True,False)] for kind in ['default','external']}
    for k,(a,b) in r.items():
        assert (a['masks'][0]==a['masks'][1])==(k=='default')
        assert b['masks'][0]!=b['masks'][1]and a['y']==b['y']
    return dict(geometry=v,rng=r)
if __name__=='__main__':
    device='cpu'
    if '--npu'in sys.argv:
        import torch_npu
        t.npu.set_device(0)
        device='npu:0'
    save(sys.argv[1],run(device,int(sys.argv[2])))
