"""An exact, independent oracle. Only inputs and physical row ownership are shared."""
from fractions import Fraction as F

INPUT=(F(2),F(3),F(-1))
def energy(q,a):
    return ((a*q[0])**2 + (a*(q[1]+q[2]))**2)/2

def shifted(q,i,h):
    r=list(q)
    r[i]+=h
    return tuple(r)

def slope(fn,q,i,eps=F(1,64)):
    return (fn(shifted(q,i,eps))-fn(shifted(q,i,-eps)))/(2*eps)

def roll(h,weights=(F(1),F(1)),x=INPUT):
    """Differentiate energy numerically in exact fractions, without any autodiff."""
    history=[]
    for a in weights:
        val=energy(x,a)
        force=tuple(-slope(lambda y:energy(y,a),x,i)for i in range(len(x)))
        x=tuple(z+h*f for z,f in zip(x,force))
        history.append((val,force,x))
    return history

def certify(h):
    weights=(F(1),F(1))
    path=roll(h)
    target=lambda w:roll(h,w)[-1][-1][1]
    part=[slope(target,weights,i)for i in (0,1)]
    assert part==[-4*h*(1-2*h)]*2
    assert target(weights)==3-4*h+4*h*h
    # Each coefficient separately enters only quadratically. A simultaneous
    # change enters quartically. Remove the h_fd**2 term by two resolutions.
    both=lambda z:target([z[0],z[0]])
    coarse=slope(both,(F(1),),0,F(1,64))
    fine=slope(both,(F(1),),0,F(1,128))
    share=(4*fine-coarse)/3
    assert share==sum(part)
    init=[slope(lambda y:roll(h,x=y)[-1][-1][1],INPUT,i) for i in range(3)]
    after=[slope(lambda y:roll(h,(F(1),),y)[0][-1][1],path[0][-1],i)for i in range(3)]
    assert after==[0,1-h,-h]
    # The alternative in chapter 10 cuts the derivative of the gathered row sums.
    stopped=[-2*h,-2*h*(1-2*h)]
    def show(v):
        if isinstance(v,(tuple,list)):return [show(n)for n in v]
        return str(v)
    return dict(h=str(h),values=show(path),readout=str(target(weights)),part=show(part),
        shared=str(share),coarse=str(coarse),fine=str(fine),initial=show(init),middle=show(after),
        stopped=show(stopped),stopped_sum=str(sum(stopped)),step_cut=show([0,part[1]]))
if __name__=='__main__':
    for h in [F(1,3),F(1,4)]:print(certify(h))
