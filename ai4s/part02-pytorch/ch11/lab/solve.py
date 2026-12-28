"""Observe the actual solver and its adjoint. Only synthetic ring trajectories."""
import math,sys
import torch as t
import torchdiffeq
from oracle import write
def initial(b):return t.tensor([[1.,-1.,1.,-1.]]*b,dtype=t.double)

class Ring(t.nn.Module):
    def __init__(self,rates):
        super().__init__()
        self.rate=t.nn.Parameter(t.tensor(rates,dtype=t.double))
        self.times=[]
    def forward(self,when,x):
        self.times.append(when.item())
        return self.rate[:,None]*(x.roll(1,-1)-x)

class Adaptive(Ring):
    def __init__(self,rates):
        super().__init__(rates)
        self.tries=[];self.reverse=[]
    def callback_accept_step(self,time,y,h):self.tries.append([time.item(),h.item(),True])
    def callback_reject_step(self,time,y,h):self.tries.append([time.item(),h.item(),False])
    def callback_accept_step_adjoint(self,time,y,h):self.reverse.append([time.item(),h.item(),True])
    def callback_reject_step_adjoint(self,time,y,h):self.reverse.append([time.item(),h.item(),False])

def run(rates,mode='direct',points=2,tol=1e-5,pin=False,fixed=0,worst=False):
    f=Ring(rates) if fixed else Adaptive(rates)
    t0=t.linspace(0.,1.,points,dtype=t.double)
    target=initial(len(rates))
    kwargs=dict(rtol=tol,atol=tol*1e-2)
    if fixed:kwargs.update(method='euler',options={'step_size':1./fixed})
    else:
        opts={'first_step':1.}
        if worst:opts['norm']=lambda v:v.square().mean(dim=-1).sqrt().amax()
        if pin:opts['step_t']=t0[-1:]
        kwargs.update(method='dopri5',options=opts)
    if mode=='adjoint':
        fn=torchdiffeq.odeint_adjoint
        if not fixed:kwargs.update(adjoint_options={'first_step':1.})
    else:fn=torchdiffeq.odeint
    saved=[]
    def pack(v):saved.append(list(v.shape));return v.detach()
    with t.autograd.graph.saved_tensors_hooks(pack,lambda v:v):
        y=fn(f,target,t0,**kwargs)
    user=y[-1,:,0].sum()
    nf=len(f.times)
    g=t.autograd.grad(user,f.rate)[0]
    v=y.detach()[:,:,0].tolist()
    result=dict(rates=rates,mode=mode,points=points,rtol=tol,atol=tol*1e-2,pin=pin,fixed=fixed,worst=worst,
        values=v,gradient=g.tolist(),nf=nf,nb=len(f.times)-nf,times=f.times,save_count=len(saved),
        saved_adjoint=saved if mode=='adjoint'else [],
        exact=[math.exp(-2*r)for r in rates],exact_da=[-2*math.exp(-2*r)for r in rates])
    if fixed:
        result.update(discrete=[(1-2*r/fixed)**fixed for r in rates],
              discrete_da=[-2*(1-2*r/fixed)**(fixed-1) for r in rates])
        assert nf==fixed
        if mode=='adjoint':
            # Reverse-time Euler, one observation interval and no intermediate resets.
            assert points==2
            control=[]
            for r in rates:
                state=(1-2*r/fixed)**fixed
                lam=1.;da=0.
                for _ in range(fixed):
                    da-=2*state*lam/fixed
                    state*=1+2*r/fixed
                    lam*=1-2*r/fixed
                control.append(da)
            assert result['gradient']==control
            result['reverse_euler']=control
    else:
        result.update(attempts=f.tries,accepted=sum(q[-1]for q in f.tries),
              rejected=sum(not q[-1]for q in f.tries),reverse=f.reverse)
        assert nf==1+6*len(f.tries)
        if mode=='adjoint':assert result['nb']==points-1+6*len(f.reverse)
    return result

def tableau(x):
    # For y' = -2*r*y this is the fifth-order Dormand-Prince step polynomial.
    # The first six Taylor terms and the extra z^6/600 follow by expanding the stages.
    return sum(x**j/math.factorial(j)for j in range(6))+x**6/600.
def replay(r,intervals):
    z=1.
    for h in intervals:z*=tableau(-2*r*h)
    return z
def paired(r,tol):
    direct=run([r],tol=tol,pin=True)
    adj=run([r],'adjoint',tol=tol,pin=True)
    steps=[h for _,h,take in direct['attempts'] if take]
    assert abs(sum(steps)-1)<1e-12 and adj['attempts']==direct['attempts']
    h=2.**-16
    ref=replay(r,steps)
    fd=(replay(r+h,steps)-replay(r-h,steps))/(2*h)
    plus,minus=[run([rate],tol=tol,pin=True)for rate in [r+h,r-h]]
    rechoose=(plus['values'][-1][0]-minus['values'][-1][0])/(2*h)
    assert abs(direct['values'][-1][0]-ref)<1e-12
    assert abs(direct['gradient'][0]-fd)<1e-8
    return dict(direct=direct,adjoint=adj,steps=steps,replay=ref,fd=fd,rechoose=rechoose,
                changed=[[(h,take)for _,h,take in z['attempts']]for z in [plus,minus]])
def main(dest):
    t.set_num_threads(1)
    q={'version':torchdiffeq.__version__}
    for k,rate in [('easy',[.25]),('hard',[3.]),('both',[.25,3.])]:
        q[k]=run(rate)
    q['worst']=run([.25,3.],worst=True)
    for points in (2,5):
        q['dense'+str(points)]=run([3.],'adjoint',points)
    for n in (2,16):
        q['fixed'+str(n)]=run([.5],fixed=n)
        q['back'+str(n)]=run([.5],'adjoint',fixed=n)
    for k,tol in [('loose',1e-3),('tight',1e-7)]:q[k]=paired(.5,tol)
    for k,v in q.items():
        if isinstance(v,dict) and 'nf' in v:
            print(k,v.get('accepted'),v.get('rejected'),v['nf'],v['nb'],v['values'][-1],v['gradient'])
    write(dest,q)
if __name__=='__main__':main(sys.argv[1])
