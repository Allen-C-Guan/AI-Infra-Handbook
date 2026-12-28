"""A four-site audit. The first graph has one site, the second has three."""
from pathlib import Path
import sys,json,hashlib,math
import torch as t
def save(path,x):
    with Path(path).open('x')as f:json.dump(x,f,indent=1,allow_nan=False)
def load(path):return json.loads(Path(path).read_text())
def sha(b):return hashlib.sha256(b).hexdigest()
def near(x,y,eps=2e-6):return math.isclose(x,y,rel_tol=eps,abs_tol=eps)
def stamp(tensor):
    q=tensor.detach().cpu().contiguous()
    return dict(head=q.flatten()[:8].tolist(),shape=list(q.shape),dtype=str(q.dtype),
                bytes=q.numel()*q.element_size(),sha=sha(q.numpy().tobytes()))
readings=[6.,-3.,-3.,-3.]
membership=[0,1,1,1]
weights={'graph':[1.,1/3,1/3,1/3],'site':[1.]*4,'area':[1.,1.,2.,4.]}
rate=1/8
speed={'adaptive':1.,'denominator':.25}
def lookup(name,i):
    return weights['site'if name in speed else name][i]
def formula(mode,theta=0.,ids=(0,1,2,3)):
    u=[readings[i] for i in ids]
    w=[math.exp(-theta*speed[mode])if i==0 and mode in speed else lookup(mode,i) for i in ids]
    dw=[-a*speed[mode] if mode in speed and i==0 else 0. for i,a in zip(ids,w)]
    loss=[.5*(theta-y)**2 for y in u]
    n=sum(a*l for a,l in zip(w,loss))
    d=sum(w)
    assert d>0
    dx=sum(a*(theta-y)for a,y in zip(w,u))
    dn=dx+sum(v*l for v,l in zip(dw,loss))
    dd=sum(dw)
    grad=(dn-n/d*dd)/d
    return dict(value=n/d,n=n,d=d,frozen=dx/d,dn=dn,dd=dd,gradient=grad,after=theta-rate*grad)
def oracle(mode):
    q=t.tensor(0.,dtype=t.float64,requires_grad=True)
    y=t.tensor(readings,dtype=q.dtype)
    a=t.stack([(-q*speed[mode]).exp(),*([q.new_ones(())]*3)])if mode in speed else t.tensor(weights[mode],dtype=q.dtype)
    value=(a*(q-y).square()).sum()/(2*a.sum())
    g,=t.autograd.grad(value,q)
    h=2.**-17
    diff=(formula(mode,h)['value']-formula(mode,-h)['value'])/(2*h)
    exact=formula(mode)
    assert near(float(g),diff,1e-8) and near(float(g),exact['gradient'],1e-10)
    return dict(exact=exact,ad=float(g),finite=diff)
class Head(t.nn.Module):
    def __init__(self,dev):
        super().__init__()
        self.bias=t.nn.Parameter(t.zeros(1,device=dev))
    def forward(self,x):return self.bias*x

def chunk(ids,mode,dev,flags=None):
    # A missing item keeps a connected forward and contributes zero mass.
    if flags is None:flags=[1.]*len(ids)
    assert len(ids)==len(flags)
    a=t.tensor([lookup(mode,i)*z for i,z in zip(ids,flags)]or [0.],device=dev)
    y=t.tensor([readings[i]for i in ids]or [0.],device=dev)
    return t.ones_like(y),y,a
def plan():
    return dict(readings=readings,membership=membership,weights=weights,rate=rate,
           solutions={k:oracle(k)for k in [*weights,*speed]})
if __name__=='__main__':save(sys.argv[1],plan())
