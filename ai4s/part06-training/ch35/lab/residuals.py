"""JAX CPU only. Inspect linearization residuals and the traced program separately."""
import os,sys,json,hashlib
from pathlib import Path
os.environ['JAX_PLATFORMS']='cpu'
import jax
import jax.numpy as j
import jaxlib
from jax._src import ad_checkpoint as ac
def inputs():
    return (j.arange(48).reshape(6,8)%13-6)/16,(j.arange(64).reshape(8,8)%9-4)/16
def body(x,w):
    for i in range(3):x=x+j.tanh(j.sin(x@w))/8
    return x
def probe(k):
    fn={'plain':body,'region':jax.checkpoint(body),'dots':jax.checkpoint(body,policy=jax.checkpoint_policies.dots_saveable)}[k]
    def target(x,w):return j.sum(j.square(fn(x,w)))/2
    x,w=inputs()
    runner=jax.value_and_grad(target,(0,1))
    value,(gx,gw)=runner(x,w)
    res=ac.saved_residuals(target,x,w)
    tree=[]
    def walk(g,path):
        for i,v in enumerate(g.eqns):
            a=path+[i]
            tree.append([a,v.primitive.name,[list(z.aval.shape)for z in v.outvars]])
            for u in v.params.values():
                q=getattr(u,'jaxpr',u)
                if hasattr(q,'eqns'):walk(q,a)
    walk(jax.make_jaxpr(runner)(x,w).jaxpr,[])
    return dict(values=[q.tolist()for q in (value,gx,gw)],jaxpr=tree,
        saved=[[list(a.shape),str(a.dtype),s.split(' from ')[0].split(' at ')[0]]for a,s in res])
def main(dest):
    check=hashlib.sha256(Path(ac.__file__).read_bytes()).hexdigest()
    d=dict(jax=jax.__version__,jaxlib=jaxlib.__version__,backend=jax.default_backend(),source=check,
           cases={k:probe(k)for k in ('plain','region','dots')})
    for v in d['cases'].values():
        for ref,act in zip(d['cases']['plain']['values'],v['values']):
            assert j.allclose(j.asarray(ref),j.asarray(act),rtol=2e-5,atol=2e-6)
    with Path(dest).open('x')as f:json.dump(d,f,allow_nan=False)
if __name__=='__main__':main(sys.argv[1])
