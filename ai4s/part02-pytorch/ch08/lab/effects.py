"""Numerical and mutable-state checks for a non-reentrant checkpoint."""
import torch as t,json,sys
from torch.utils.checkpoint import checkpoint
from pathlib import Path
from plans import example,residual

def toy(use,preserve,drift):
    t.manual_seed(1804)
    x=t.ones(4,dtype=t.float64,requires_grad=True)
    log=[]
    def block(v):
        noise=t.rand_like(v)
        scale=len(log)+1 if drift else 1
        log.append([scale,noise.tolist()])
        return (v*(noise*scale)).square()
    y=checkpoint(block,x,use_reentrant=False,preserve_rng_state=preserve) if use else block(x)
    y.sum().backward()
    return dict(steps=log,y=y.tolist(),dx=x.grad.tolist(),after=t.rand(1).item())

def stage(use):
    m,z=example();p=z.clone().requires_grad_()
    phase=['start'];seen=[]
    def log(net,inputs):seen.append(phase[0])
    hook=m.register_forward_pre_hook(log)
    phase[0]='call'
    try:
        if use=='region':r=checkpoint(lambda q:residual(m,q,2),p,use_reentrant=False)
        else:
            def field(q):return checkpoint(m,q,use_reentrant=False)if use=='model'else m(q)
            u=field(p);phase[0]='first'
            gx,gs=t.autograd.grad(u.sum(),p,create_graph=True)[0].unbind(1)
            phase[0]='second';gxx=t.autograd.grad(gx.sum(),p,create_graph=True)[0][:,0]
            r=gs-(24/512)*gxx
        phase[0]='loss';loss=r.square().mean();phase[0]='parameters';loss.backward()
    finally:hook.remove()
    return seen

def main(out):
    t.set_num_threads(1)
    q={k:toy(*a)for k,a in dict(base=(False,True,False),stable=(True,True,False),
              rng=(True,False,False),state=(True,True,True)).items()}
    assert all(v['y']==q['base']['y']for v in q.values())
    assert q['base']['dx']==q['stable']['dx'] and q['base']['after']==q['stable']['after']
    assert q['state']['dx']!=q['base']['dx'] and q['rng']['dx']!=q['base']['dx']
    d=dict(samples=q,rng_bytes=t.get_rng_state().untyped_storage().nbytes(),
        stages={k:stage(k)for k in ('full','model','region')})
    with out.open('x')as f:json.dump(d,f,indent=1)
    print(d['stages'],d['rng_bytes'],[v['dx'][0]for v in q.values()])
if __name__=='__main__':main(Path(sys.argv[1]))
