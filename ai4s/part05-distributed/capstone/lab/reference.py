"""An unpartitioned CPU oracle. Coordinates are [channel, y, x] throughout."""
from dataclasses import dataclass
from pathlib import Path
from math import prod
import sys
import torch as t
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parents[1]/'ch31'/'lab'))
sys.path.insert(0,str(base))
from world import trial,clocks,measure,stamp,save,load,sha,dist

def cuts(n):
    assert n>=4
    return [n//4+int(i<n%4)for i in range(4)]
def sl(a,i):
    return slice(sum(a[:i]),sum(a[:i+1]))
@dataclass(frozen=True)
class Case:
    h:int
    w:int
    c:int
    k:int
    n:int
    every:bool=False
    cross:bool=False

    def __post_init__(self):
        assert min(self.w,self.h)>=8 and 1<=self.k<=(self.w+1)//2 and self.n>=1
    @property
    def shape(self):return self.c,self.h,self.w
    @property
    def tags(self):return dict(vars(self))
    @property
    def basis(self):return 2*self.k-1
    def part(self,x,r):return x[...,sl(cuts(self.w),r)].contiguous()
    def plan(self,axis):
        # Split into slices along axis, join along x.
        return [[p*q*self.shape[1-axis] for q in cuts(self.shape[axis])] for p in cuts(self.w)]
    def account(self):
        def remote(a):return sum(sum(row)-row[i] for i,row in enumerate(a))
        m=self.plan(1)
        ch=self.plan(0) if self.c>=4 else None
        n=self.n
        horizontal=8*self.c*self.h
        vertical=6*self.w*self.c
        between=(1+(n if self.every else 1))
        return dict(rows=m,channels=ch,one=remote(m),horizontal=horizontal,vertical=vertical,
                    offrank={'return':n*(2*remote(m)+horizontal),'each':n*(2*remote(m)+vertical),
                      'stay':between*remote(m)+n*vertical,'partial':n*horizontal,
                      'channel':between*remote(ch)if ch else None},
                    reduced_input_per_rank={'partial':n*self.h*self.c*self.basis,
                           'channel':n*self.h*self.w if self.cross and ch else 0})

def field(p,seed=0):
    # Seed zero is the hand example. Other seeds perturb values, not geometry.
    k,i,j=t.meshgrid(*(t.arange(q) for q in p.shape),indexing='ij')
    u=((31*i+7*j+3*k+seed)%29-14).double()/16
    y=((11*i+5*j+2*k+seed*3)%17-8).double()/16
    m=((1+i%3)*(1+((i+2*j)%5==0))).double()
    return u,y,m,t.tensor([.5,.125,-.0625,.25],dtype=t.float64)
def spectral(x,k):
    z=t.fft.rfft(x,dim=-1)
    return t.fft.irfft(z*(t.arange(z.shape[-1])<k),n=x.shape[-1],dim=-1)
def exact(p,data,train=False):
    u,target,m,w=data
    u=u.detach().requires_grad_(train)
    w=w.detach().requires_grad_(train)
    z=u;out=[]
    for j in range(p.n):
        lr=z.roll(1,2)+z.roll(-1,2)
        ud=t.cat([z[:,:1],z[:,:-1]],1)+t.cat([z[:,1:],z[:,-1:]],1)
        v=w[0]*z+w[1]*lr+w[2]*ud+w[3]*spectral(z,p.k)
        if p.cross:v=v+z.mean(0,keepdim=True)/8
        z=t.tanh(v)
        if p.every or j==p.n-1:out.append(z.detach())
    if train:
        loss=((z-target).square()*m).sum()/(2*m.sum())
        dx,dw=t.autograd.grad(loss,(u,w))
        out.extend([loss.detach(),dx,dw,w.detach()-.25*dw])
    return out
def gold(p,ref,r,train=False):
    frames=len(ref)-4*train
    return [p.part(x,r) if i<frames or (train and i==frames+1) else x for i,x in enumerate(ref)]
def direction(p,data):
    # Local checking of shared-weight gradient by a central difference.
    a=exact(p,data,True)
    d=t.tensor([1,-2,1,3],dtype=t.float64)/4
    h=2.**-16
    y,m,w=data[1:]
    def value(z):
        out=exact(p,(*data[:3],z))[-1]
        return (.5*((out-y).square()*m).sum()/m.sum()).item()
    fd=(value(w+h*d)-value(w-h*d))/(2*h)
    ad=float(a[-2]@d)
    assert abs(fd-ad)<1e-8
    return dict(ad=ad,finite=fd)

def small():
    result={}
    for n in [1,2,4,8]:
        p=Case(9,12,3,3,n)
        d=field(p);u,y,m,w=d
        a=exact(p,d,True)
        result[n]=dict(account=p.account(),masses=[p.part(m,i).sum().item()for i in range(4)],
                       out=a[0].tolist(),loss=a[1].item(),grad=a[-2].tolist(),step=a[-1].tolist(),**direction(p,d))
    return result
if __name__=='__main__':save(sys.argv[1],small())
