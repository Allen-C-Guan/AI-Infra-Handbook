"""Independent reference by direct periodic shifts. No FFT, scatter kernel or autograd."""
from pathlib import Path
import math,sys,json
import torch as t

def validate(base,n,alpha):
    if type(n)!=int or n<3:raise ValueError('ring must have at least three grid sites')
    if not base or any(type(i)!=int or i<0 or i>=n for i in base):
        raise ValueError('cell out of range')
    if alpha.shape!=(len(base),) or not alpha.is_floating_point():
        raise ValueError('one fraction per sensor')
    if not ((alpha>0)&(alpha<1)).all():raise ValueError('cell interior only')

def sample(n,p,b,c=37,frame=0):
    # Shared, not necessarily distinct grid cells. Fractions are strictly interior.
    base=tuple((7*j+j//7+3)%n for j in range(p))
    a=((t.arange(p)*3+1)%7+1).float()/8
    def values(shape,key):
        return t.randn(shape,generator=t.Generator().manual_seed(key))*.125
    h=values((n,),721)/math.sqrt(n)
    return base,a,h,values((b,p,c),733+frame),values((b,p,c),749+frame)

def example():
    return ((0,1,3),t.tensor([.25,.5,.75]),t.tensor([1.,2.,0.,0.]),
            t.tensor([[[4.],[2.],[4.]]]),t.tensor([[[1.],[-2.],[3.]]]))

def neighbors(base,n,dtype):
    left=t.tensor(base)
    s=t.eye(n,dtype=dtype)
    return left,(left+1)%n,s[:,left],s[:,(left+1)%n]

def manual(inputs,nonlinear=False):
    # The derivative returned for a is with respect to the fractional cell position,
    # so a physical spacing other than one would introduce an extra scale.
    base,a,h,x,g=inputs
    n=len(h)
    validate(base,n,a)
    a,h,x,g=(u.detach().double().cpu()for u in [a,h,x,g])
    left,right,e0,e1=neighbors(base,n,x.dtype)
    A=e0*(1-a)+e1*a
    u=A@x
    v=t.zeros_like(u)
    for k in range(n):v+=h[k]*u.roll(k,1)
    z=v.tanh()if nonlinear else v
    y=A.T@z
    dz=A@g
    dv=dz*(1-z*z)if nonlinear else dz
    du=t.zeros_like(u)
    dh=t.empty_like(h)
    for k in range(n):
        du+=h[k]*dv.roll(-k,1)
        dh[k]=(dv*u.roll(k,1)).sum()
    dx=A.T@du
    def slope(up,grid):
        return (up*(grid[:,right]-grid[:,left])).sum((0,2))
    read=slope(g,z)
    write=slope(x,du)
    return dict(A=A,u=u,z=z,y=y,dz=dz,du=du,dx=dx,read=read,write=write,da=read+write,dh=dh,
                loss=(y*g).sum())

def brute(inputs):
    # An explicit array of Python scalars for the single-column classroom case.
    base,a,h,x,g=inputs;n=len(h)
    values=x.flatten().tolist();weights=a.tolist();filt=h.tolist()
    parts=[[(j,1-v),((j+1)%n,v)]for j,v in zip(base,weights)]
    u=[0.]*n
    for feature,pair in zip(values,parts):
        for j,w in pair:u[j]+=w*feature
    v=[sum(filt[(i-j)%n]*u[j]for j in range(n))for i in range(n)]
    y=[sum(v[j]*w for j,w in pair)for pair in parts]
    return sum(w*t0 for w,t0 in zip(y,g.flatten().tolist()))

def lesson():
    data=example();base,a,h,x,g=data;r=manual(data)
    assert r['loss']==brute(data)
    assert r['u'].ravel().tolist()==[6,2,1,1]
    assert r['y'].ravel().tolist()==[9.5,9.5,6.75]
    diffs={}
    for index,key in ((1,'da'),(2,'dh'),(3,'dx')):
        test=[]
        for j in range(data[index].numel()):
            vals=[]
            for sign in [-1,1]:
                q=list(data)
                q[index]=q[index].double().clone()
                q[index].view(-1)[j]+=sign/1024
                vals.append(brute(q))
            test.append((vals[1]-vals[0])*512)
        assert test==r[key].ravel().tolist(),(key,test,r[key])
        diffs[key]=test
    shifted=tuple((j+1)%4 for j in base)
    eq=manual((shifted,a,h,x,g))
    for k in ('y','da','dh','dx'):assert t.equal(eq[k],r[k])
    assert not t.equal(r['u'],eq['u'])
    failures={}
    for name,cell,weights in [('negative',(-1,1,3),a),('end',(0,1,4),a),
           ('knot',base,t.tensor([0.,.5,.75])),('nan',base,t.tensor([.25,t.nan,.75])),
           ('missing',base,a[:-1])]:
        try:validate(cell,4,weights)
        except ValueError as err:failures[name]=str(err)
        else:raise AssertionError(name)
    return dict(values={k:q.squeeze().tolist()for k,q in r.items()},finite=diffs,
                shifted=eq['u'].squeeze().tolist(),refused=failures)
if __name__=='__main__':
    print(json.dumps(lesson(),indent=1))
