"""Transfer: prescribed active rows versus a compact PINN residual request."""
import torch as t
from pathlib import Path
import sys,os
from capture import Backend,describe
from sample import batch,oracle,VALID,write

def point(z,p):
    def u(x):return p[0]*x**3+p[1]*x
    return t.func.grad(t.func.grad(u))(z)+u(z)
def masked(x,p,ptr):
    active=ptr[1:]>ptr[:-1]
    residual=t.vmap(point,in_dims=(0,None))(x,p)
    count=active.sum()
    loss=t.where(active,residual.square(),0.).sum()/count.clamp(min=1)
    return count>0,loss
def gathered(x,p,ptr):
    active=ptr[1:]>ptr[:-1]
    rows=active.nonzero().flatten()
    residual=t.vmap(point,in_dims=(0,None))(x.index_select(0,rows),p)
    count=active.sum()
    return count>0,residual.square().sum()/count.clamp(min=1)
def oracle_point(x,p,ids):
    pos=[x[k]for k in sorted(set(ids))]
    a,b=p
    d=[(z**3+6*z,z)for z in pos]
    r=[a*g+b*h for g,h in d]
    if not d:return dict(accepted=False)
    return dict(accepted=True,loss=sum(z*z for z in r)/len(d),
        grad=[2*sum(v[k]*z for v,z in zip(d,r))/len(d) for k in (0,1)])
def trial(fn,mode):
    t._dynamo.reset()
    obs=Backend(mode)
    entry=fn if mode=='eager'else t.compile(fn,backend=obs,fullgraph=True,dynamic=False)
    out={}
    for key in VALID:
        m,i,ptr=batch(key)
        oracle(m,i,ptr)
        obs.request=key
        x=t.tensor([-1.,0.,1.,2.])
        p=t.tensor([.5,2.],requires_grad=True)
        try:
            ok,loss=entry(x,p,ptr)
            result=dict(accepted=bool(ok))
            if result['accepted']:
                dp=t.autograd.grad(loss,p)[0]
                result.update(loss=loss.item(),grad=dp.tolist())
        except Exception as exc:
            out[key]=dict(error=describe(exc));break
        out[key]=result
        answer=oracle_point(x.tolist(),p.tolist(),i.tolist())
        t.testing.assert_close(result,answer,rtol=2e-5,atol=1e-5)
    return dict(outputs=out,n_graphs=len(obs.graphs),calls=[v['id'] for v in obs.executions],
             ops=[v['ops']for v in obs.graphs])
def main(dest):
    t.set_num_threads(1)
    os.environ['TORCHINDUCTOR_CACHE_DIR']=str(dest.parent/(dest.stem+'-cache'))
    data={}
    for f in (masked,gathered):
        data[f.__name__]={key:trial(f,key)for key in ['eager','capture','inductor']}
        print(f.__name__,data[f.__name__]['inductor']['outputs'],flush=True)
    write(dest,data)
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
