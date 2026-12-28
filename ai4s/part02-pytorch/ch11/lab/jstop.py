"""Data-dependent exit versus an explicitly bounded simulation."""
from jaxring import j,jax,lax,step
from oracle import write,start
import sys
def dynamic(x,a,threshold):
    def advance(c):return step(c[0],a),c[1]+1
    def test(c):return (c[1]<4)&(c[0][2]<threshold)
    return lax.while_loop(test,advance,(x,j.array(0)))
def masked(x,a,threshold):
    def body(c,_):
        y,i=c
        active=y[2]<threshold
        return (j.where(active,step(y,a),y),i+active),active
    return lax.scan(body,(x,j.array(0)),None,length=4)
def measure():
    x=j.array(start());a=j.array(.25,dtype=j.float64)
    data={}
    for target in (.2,.4,.95):
        u=j.array(target)
        y,i=jax.jit(dynamic)(x,a,u)
        (z,n),active=jax.jit(masked)(x,a,u)
        assert i==n and j.array_equal(y,z)
        _,d=jax.jvp(lambda v:dynamic(x,v,u)[0],(a,),(j.ones_like(a),))
        g=jax.grad(lambda v:masked(x,v,u)[0][0][2])(a)
        assert g==d[2]
        data[str(target)]=dict(end=y.tolist(),steps=i.item(),mask=active.tolist(),forward=d[2].item(),reverse=g.item())
    try:jax.grad(lambda v:dynamic(x,v,u)[0][2])(a)
    except Exception as ex:data['error']=[type(ex).__name__,str(ex).splitlines()[0]]
    else:raise AssertionError
    def loss(v):return masked(x,v,j.array(.25))[0][0][2]
    h=2.**-12
    data['edge']=dict(left=loss(a-h).item(),right=loss(a+h).item(),
        finite=((loss(a+h)-loss(a-h))/(2*h)).item(),autograd=jax.grad(loss)(a).item())
    data['ir']=str(jax.make_jaxpr(masked)(x,a,u))
    data['while_ir']=str(jax.make_jaxpr(dynamic)(x,a,u))
    return data
if __name__=='__main__':write(sys.argv[1],measure())
