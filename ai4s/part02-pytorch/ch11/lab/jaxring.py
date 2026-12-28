"""JAXPR, StableHLO, HLO and actual output are different observations."""
import sys,re,os
os.environ.update(JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',JAX_ENABLE_COMPILATION_CACHE='0')
import jax, jax.numpy as j
jax.config.update("jax_enable_x64",True)
from jax import lax
from oracle import write,start,suite

def step(x,a):
    return x+a*(j.roll(x,1,axis=-1)-x)
def explicit(x,w):
    def body(c,a):
        y=step(c,a)
        return y,y
    return lax.scan(body,x,w)
def ring(x,a,n,keep=False):
    def body(c,_):
        y=step(c,a)
        return y,y if keep else None
    return lax.scan(body,x,None,length=n)
def python(x,a,n):
    for _ in range(n):x=step(x,a)
    return x
def form(n,mode):
    if mode=='python':return lambda x,a:python(x,a,n)
    if mode=='history':return lambda x,a:ring(x,a,n,True)
    if mode=='grad':return jax.value_and_grad(lambda x,a:ring(x,a,n)[0][2],argnums=(0,1))
    return lambda x,a:ring(x,a,n)[0]
def clean(text):
    return re.sub(r'0x[0-9a-fA-F]{7,}','0xADDR',str(text))
def inspect(n,mode):
    f=form(n,mode)
    x=j.array(start());a=j.array(.25,dtype=j.float64)
    prog=jax.make_jaxpr(f)(x,a)
    lower=jax.jit(f).lower(x,a)
    stable=clean(lower.as_text())
    hlo=clean(lower.compiler_ir(dialect='hlo').as_hlo_text())
    compiled=lower.compile()
    out=compiled(x,a)
    jax.block_until_ready(out)
    details=[]
    for e in prog.jaxpr.eqns:
        if e.primitive.name=='scan':
            p=e.params
            details.append(dict(length=p['length'],reverse=p['reverse'],carry=p['num_carry'],
                                constants=p['num_consts'],body=[z.primitive.name for z in p['jaxpr'].jaxpr.eqns],
                                outs=[str(z.aval)for z in e.outvars]))
    return dict(n=n,mode=mode,ir=clean(prog),top=[e.primitive.name for e in prog.jaxpr.eqns],
                scans=details,stable=stable,hlo=hlo,while_ops=stable.count('stablehlo.while'),
                hlo_while=hlo.count(' while('),leaves=[z.tolist()for z in jax.tree.leaves(out)])
def effects():
    marks=[]
    @jax.jit
    def call(x,token):
        marks.append(list(x.shape))
        return step(x,.25),token+1
    calls=[];token=j.array(0)
    for k,size in ((0,4),(1,4),(0,5)):
        x=j.array(start(k,size))
        y,token=call(x,token)
        jax.block_until_ready(y)
        calls.append([len(marks),token.item(),y.tolist()])
    @jax.jit
    def bad(x):
        x[0]=0.
        return x
    try:bad(x)
    except Exception as exc:err=[type(exc).__name__,str(exc).splitlines()[0]]
    else:raise AssertionError
    @jax.jit
    def changed(x):
        return x.at[0].set(0.)
    return dict(marks=marks,calls=calls,error=err,before=x.tolist(),after=changed(x).tolist())
def axes():
    x=j.array([start(),start(1)]);a=j.array(.25,dtype=j.float64);w=j.full((2,),a)
    def read(state,v):return ring(state,v,2)[0][2]
    grad_each=jax.vmap(jax.grad(read,1),in_axes=(0,None))(x,a)
    many=jax.vmap(read,in_axes=(0,None))
    def one_frame(state,v):return step(state,v)
    wrong=jax.vmap(one_frame,in_axes=(None,0))(x[0],w)
    def member(z):return explicit(z,w)[1]
    def body(c,v):
        y=jax.vmap(step,in_axes=(0,None))(c,v)
        return y,y
    temporal=lax.scan(body,x,w)[1]
    members=jax.vmap(member)(x)
    assert j.array_equal(temporal,members.swapaxes(0,1))
    return dict(output=many(x,a).tolist(),each=grad_each.tolist(),sum=jax.grad(lambda v:many(x,v).sum())(a).item(),
         mean=jax.grad(lambda v:many(x,v).mean())(a).item(),wrong=wrong.tolist(),by_member=members.tolist(),by_time=temporal.tolist())
def restart():
    # State belongs to one member. Each step consumes exactly one subkey.
    def block(state,n):
        def body(c,_):
            x,k,i=c
            k,kick=jax.random.split(k)
            draw=jax.random.randint(kick,(),0,8)
            y=step(x,.25).at[i % 4].add(draw.astype(x.dtype)/8.)
            return (y,k,i+1),draw
        return lax.scan(body,state,None,length=n)
    initial=(j.array(start()),jax.random.key(11),j.array(0))
    def pack(c,draw):
        return dict(x=c[0].tolist(),key=jax.random.key_data(c[1]).tolist(),i=c[2].item(),draw=draw.tolist())
    end,d=block(initial,6)
    a,d0=block(initial,2)
    # Round trip through a portable representation.
    z=pack(a,d0)
    b=(j.array(z['x']),jax.random.wrap_key_data(j.array(z['key'],dtype=j.uint32)),j.array(z['i']))
    data={'all':pack(end,d),'pause':z}
    for k,c in [('resume',b),('lost_key',(b[0],initial[1],b[2])),('lost_step',(b[0],b[1],initial[2]))]:
        data[k]=pack(*block(c,4))
    return data
def main(dest):
    proofs={}
    for k,q in suite().items():
        x=j.array(q['x']);w=j.array(q['steps'])
        end,hist=jax.jit(explicit)(x,w)
        grad=jax.grad(lambda v:explicit(x,v)[0][2])(w)
        assert hist.tolist()==q['frames'] and grad.tolist()==q['partial']
        proofs[k]=dict(end=end.tolist(),grad=grad.tolist())
    data=dict(jax=jax.__version__,platform=jax.default_backend(),proofs=proofs,effects=effects(),axes=axes(),restart=restart())
    data['representations']=[inspect(n,m) for n,m in [(2,'python'),(2,'scan'),(16,'python'),(16,'scan'),(16,'history'),(16,'grad')]]
    for r in data['representations']:print(r['n'],r['mode'],len(r['top']),r['while_ops'],r['hlo_while'],r['scans'])
    write(dest,data)
if __name__=='__main__':main(sys.argv[1])
