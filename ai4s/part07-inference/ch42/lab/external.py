"""CPU only. The bridge implements one first-order pullback, never higher orders."""
import jax
import jax.numpy as j
import diffrax as df
import torch as t
import torchdiffeq as ode
import json,sys,math
from pathlib import Path
from service import inputs,execute,Request,aslist
class Energy(t.autograd.Function):
    @staticmethod
    def forward(ctx,x):
        a=jax.dlpack.from_dlpack(x.detach().contiguous())
        y,pull=jax.vjp(lambda q:(q[:,1]-q[:,0])**2,a)
        ctx.pull=pull
        return t.from_dlpack(y.block_until_ready())
    @staticmethod
    @t.autograd.function.once_differentiable
    def backward(ctx,v):
        g,=ctx.pull(jax.dlpack.from_dlpack(v.detach().contiguous()))
        return t.from_dlpack(g.block_until_ready())
def first(x,k,idx):
    # The bridge is declared only for two points, coefficient 2 and edge 0 -> 1.
    if k.item()!=2 or list(x.shape)[1:]!=[2] or [q.item()for q in idx]!=[0,1]:
        raise ValueError('bridge contract')
    e=Energy.apply(x)
    return e,-t.autograd.grad(e.sum(),x)[0]
def bridge():
    x=t.tensor([[1.,3.],[1.,5.]],requires_grad=True)
    u=jax.dlpack.from_dlpack(x.detach())
    raw=t.from_dlpack(((u[:,1]-u[:,0])**2).block_until_ready())
    assert not raw.requires_grad
    y=Energy.apply(x)
    seed=t.tensor([2.,-1.])
    g,=t.autograd.grad(y,x,seed)
    assert aslist(g)==[[-8,8],[8,-8]]
    args=inputs('cpu')
    q=execute(Request('force',external=True),args,external=first)
    invalid=inputs('cpu');invalid[1].fill_(1.)
    try:execute(Request('force',external=True),invalid,external=first)
    except ValueError:pass
    else:raise AssertionError()
    return dict(raw=aslist(raw),node=raw.requires_grad,seed=aslist(seed),grad=aslist(g),force=list(map(aslist,q)))

def torch_run(rate,points):
    class Model(t.nn.Module):
        def __init__(self):
            super().__init__();self.calls=[];self.steps=[]
        def forward(self,x,y):
            self.calls.append([x.item(),y.item()])
            return -rate*y
        def callback_step(self,x,y,dt):
            self.steps.append(dict(t=x.item(),y=y.item(),h=dt.item(),before=len(self.calls)))
        def record(self,keep):
            self.steps[-1].update(keep=keep,after=len(self.calls))
        def callback_accept_step(self,*args):self.record(True)
        def callback_reject_step(self,*args):self.record(False)
    m=Model()
    q=t.tensor(1.,dtype=t.float64,requires_grad=True)
    times=t.tensor(points,dtype=t.float64)
    ys=ode.odeint(m,q,times,method='dopri5',rtol=1e-5,atol=1e-7,options={'first_step':1.})
    grad,=t.autograd.grad(ys[-1],q)
    assert abs(grad.item()-math.exp(-rate))<4e-5
    return dict(steps=m.steps,calls=m.calls,times=points,values=aslist(ys),grad=grad.item())
def diffrax(rate):
    def run(y):
        z=df.diffeqsolve(df.ODETerm(lambda t,v,args:-rate*v),df.Dopri5(),0.,1.,1.,y,
             stepsize_controller=df.PIDController(rtol=1e-5,atol=1e-7),
             saveat=df.SaveAt(ts=j.array([0.,.25,.5,.75,1.])),
             adjoint=df.RecursiveCheckpointAdjoint(),max_steps=128)
        return z.ys[-1],(z.ys,z.stats)
    (value,(ys,stats)),grad=jax.value_and_grad(run,has_aux=True)(j.array(1.))
    assert abs(float(grad)-math.exp(-rate))<4e-5
    return dict(values=ys.tolist(),grad=float(grad),stats={k:int(v)for k,v in stats.items()})
def main():
    if not __debug__:raise RuntimeError('enable assertions')
    t.set_num_threads(1)
    if jax.default_backend()!='cpu':raise ValueError('CPU lab')
    v=bridge()
    jax.config.update('jax_enable_x64',True)
    r=dict(bridge=v,versions=[jax.__version__,df.__version__,ode.__version__,t.__version__],solvers={})
    for rate in (1,8):
        full=torch_run(rate,[0.,.25,.5,.75,1.]);alone=torch_run(rate,[0.,1.])
        assert full['calls']==alone['calls']and full['steps']==alone['steps']
        r['solvers'][rate]=dict(torch=full,two=alone['values'],diffrax=diffrax(rate))
    with Path(sys.argv[1]).open('x')as f:json.dump(r,f,indent=1,allow_nan=False)
if __name__=='__main__':main()
