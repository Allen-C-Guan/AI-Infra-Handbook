"""Discretize then differentiate vs integrate an augmented system. CPU FP64."""
from world import *
from importlib.metadata import version
import math,torchdiffeq
class Scalar(t.nn.Module):
    def __init__(self,p):
        super().__init__()
        self.rate=t.nn.Parameter(t.tensor(p,dtype=t.float64))
        self.calls=0
    def forward(self,now,y):
        self.calls+=1
        return self.rate*y
def solve(n,choice,p=-1.5):
    f=Scalar(p)
    init=t.ones((),dtype=t.float64,requires_grad=True)
    times=t.linspace(0,1,n+1 if choice=='dense'else 2,dtype=t.float64)
    cfg=dict(method='euler',options={'step_size':1/n})
    if choice=='ad':fn=torchdiffeq.odeint
    else:
        fn=torchdiffeq.odeint_adjoint
        cfg.update(adjoint_method='rk4'if choice=='rk4'else 'euler',adjoint_options={'step_size':1/n})
    sol=fn(f,init,times,**cfg)
    nf=f.calls
    dx,dp=t.autograd.grad(sol[-1],(init,f.rate))
    a=(1+p/n)
    target=a**n
    val=float(sol[-1].detach())
    assert abs(val-target)<2e-12
    discrete=a**(n-1)
    cont=math.exp(p)
    if choice=='ad':assert abs(dp.item()-discrete)<1e-11
    if choice=='back':
        pred=target*sum((1-(p/n)**2)**k for k in range(n))/n
        assert abs(dp.item()-pred)<2e-11
    if choice=='dense':assert abs(dp.item()-target)<1e-11
    return dict(p=p,n=n,method=choice,output=val,dx=dx.item(),dp=dp.item(),reference=discrete,exact=cont,
                discrete_error=abs(dp.item()-discrete),continuous_error=abs(dp.item()-cont),points=len(sol),
                forward=nf,backward=f.calls-nf)
def run():
    path=Path(torchdiffeq.__file__).parent/'_impl/adjoint.py'
    return dict(source=sha(path.read_bytes()),version=version('torchdiffeq'),
        data=[solve(n,k)for n in [4,8,16,32,64,128,256]for k in ('ad','back','dense','rk4')])
if __name__=='__main__':save(sys.argv[1],run())
