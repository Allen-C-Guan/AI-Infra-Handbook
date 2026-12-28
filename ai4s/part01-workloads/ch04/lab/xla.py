"""JAX CPU: preserve legal-domain contract and inspect selected lowerings."""
import os,sys,json
from pathlib import Path
os.environ['JAX_PLATFORMS']='cpu'
import jax,jaxlib
from jax import numpy as jnp
import numpy as np
def agg(a,i,s):return a.at[i].add(s)
def objective(a,i,s):return .5*jnp.square(agg(a,i,s)).sum()
def main(folder):
    cfg=json.loads((folder/'ops.json').read_text())
    x,i,m=[jnp.asarray(cfg[k],dtype=t)for k,t in [('base',jnp.float32),('dst',jnp.int32),('messages',jnp.float32)]]
    lowered=jax.jit(agg).lower(x,i,m)
    stable=str(lowered.compiler_ir(dialect='stablehlo'))
    compiled=lowered.compile()
    y=compiled(x,i,m).block_until_ready()
    ga,gs=jax.jit(jax.grad(objective,argnums=(0,2)))(x,i,m)
    _,hv=jax.jvp(lambda v:jax.grad(objective,argnums=2)(x,i,v),(m,),(jnp.ones_like(m),))
    jax.block_until_ready((ga,gs,hv))
    for actual,k in [(y,'y'),(ga,'dbase'),(gs,'ds'),(hv,'expected_hvp')]:
        np.testing.assert_array_equal(np.asarray(actual),cfg['train']['index1'][k])
    # Index conventions are backend-level facts. Invalid inputs are rejected by our portable API.
    bad=jnp.array([-1,4],dtype=jnp.int32)
    limit=agg(jnp.zeros((4,),dtype=jnp.float32),bad,jnp.array([7.,9.]))
    out=dict(jax=jax.__version__,jaxlib=jaxlib.__version__,platform=jax.default_backend(),
             y=np.asarray(y).tolist(),da=np.asarray(ga).tolist(),ds=np.asarray(gs).tolist(),
             hv=np.asarray(hv).tolist(),outside_contract=np.asarray(limit).tolist(),
             ir=stable,jaxpr=str(jax.make_jaxpr(agg)(x,i,m)))
    assert 'stablehlo.scatter' in stable
    with (folder/'xla.json').open('x')as f:json.dump(out,f,indent=2)
    print(out['platform'],out['outside_contract'])
if __name__=='__main__':main(Path(sys.argv[1]))
