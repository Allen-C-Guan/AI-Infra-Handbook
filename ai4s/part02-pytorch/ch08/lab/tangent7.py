"""Restricted differential program for this pointwise network, without a custom device operator.
Only supports Field (Linear/Tanh/Linear/Tanh/Linear). Returns the same residual objective inputs.
No batching across coupled sites, no gradients requested with respect to the original coordinates."""
import math,torch as t
from torch import nn
from torch.nn.functional import linear

def affine(layer,state,packed):
    # Bias belongs to the value only. The three directional channels carry no bias.
    if packed:
        val,dx,ds,dxx=linear(t.stack(state),layer.weight).unbind(0)
        return val+layer.bias,dx,ds,dxx
    return (layer(state[0]),*(linear(q,layer.weight) for q in state[1:]))

def tanh(state):
    v,dx,ds,dxx=state
    y=v.tanh()
    a=1-y.square()
    return y,a*dx,a*ds,a*(dxx-2*y*dx.square())

def field_values(m,pts,packed=True):
    from baseline7 import Field
    if type(m)!=Field or list(map(type,m.net))!=[nn.Linear,nn.Tanh,nn.Linear,nn.Tanh,nn.Linear]:
        raise TypeError('only the explicit pointwise Field is implemented')
    if pts.requires_grad:raise ValueError('request requires a separate coordinate path')
    xi,s=pts.unbind(1);w=2*math.pi
    c=(w*xi).cos();sn=(w*xi).sin();zero=t.zeros_like(s)
    def vec(*a):return t.stack(a,dim=-1)
    state=(vec(c,sn,s),vec(-w*sn,w*c,zero),vec(zero,zero,t.ones_like(s)),vec(-w*w*c,-w*w*sn,zero))
    for layer in m.net:
        state=affine(layer,state,packed)if isinstance(layer,nn.Linear)else tanh(state)
    f,fx,fs,fxx=[v.squeeze(-1) for v in state]
    return c+s*f,-w*sn+s*fx,f+s*fs,-w*w*c+s*fxx

def residual(m,pts,packed):
    from baseline7 import T
    _,_,us,uxx=field_values(m,pts,packed)
    return us-T*uxx
