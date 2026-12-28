"""A synthetic scalar-energy request, not a particular scientific model."""
import torch as t,sys,json
from pathlib import Path
import rows

def run(fn):
    q=t.tensor([[2.],[3.],[-1.]],dtype=t.double,requires_grad=True)
    a=t.tensor(2.,dtype=t.double,requires_grad=True)
    p=t.tensor([0,1,1,3,3])
    energy=fn(a*q,p).square().sum()/2
    force=-t.autograd.grad(energy,q,create_graph=True)[0]
    obj=force.square().sum()/2
    try:da=t.autograd.grad(obj,a)[0].item()
    except RuntimeError as err:da=str(err).splitlines()[0]
    return dict(energy=energy.item(),force=force.flatten().tolist(),loss=obj.item(),parameter=da)

def independent(a):
    q=[2.,3.,-1.]
    def energy(p):return ((a*p[0])**2+(a*(p[1]+p[2]))**2)/2
    force=[]
    h=2.**-10
    for i in range(3):
        plus=q.copy();minus=q.copy()
        plus[i]+=h;minus[i]-=h
        force.append((energy(minus)-energy(plus))/(2*h))
    return sum(x*x for x in force)/2

def main(dest):
    t.set_num_threads(1)
    data={k:run(f) for k,f in [('native',rows.native),('combo',rows.composite),
                    ('custom',rows.correct),('double',rows.double),('stop',rows.cut)]}
    h=2.**-10
    data['fd']=(independent(2+h)-independent(2-h))/(2*h)
    assert abs(data['fd']-192)<1e-3
    assert data['combo']==data['custom']
    with dest.open('x')as f:json.dump(data,f,indent=1)
    print(data)
if __name__=='__main__':main(Path(sys.argv[1]))
