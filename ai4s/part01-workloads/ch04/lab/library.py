"""Separate examination of plan compatibility and of geometric channel segments."""
from pathlib import Path
import json,sys,math
import numpy as np
import torch
import cuequivariance as cue

def fft():
    # Same shape, different distance along the last axis. No GPU plan is queried.
    a=torch.arange(16,dtype=torch.float64).view(2,8).contiguous()
    pad=torch.full((2,16),-17.,dtype=torch.float64);pad[:,::2]=a
    b=pad[:,::2]
    c=torch.arange(18,dtype=torch.float64).view(2,9)
    values={}
    for name,x in [('plain',a),('step2',b),('odd',c)]:
        spec=torch.fft.rfft(x,dim=1)
        ref=torch.tensor(np.fft.rfft(x.numpy(),axis=1))
        torch.testing.assert_close(spec,ref)
        fixed=torch.fft.irfft(spec,n=x.size(1),dim=1)
        torch.testing.assert_close(fixed,x)
        y=torch.fft.irfft(spec,dim=1)
        values[name]=dict(shape=list(x.shape),stride=list(x.stride()),dtype=str(x.dtype),
                          spectrum=list(spec.shape),implicit_length=y.size(1),
                          roundtrip=float((fixed-x).abs().max()))
    wrong=pad.as_strided((2,8),(8,1))
    error=float((torch.fft.rfft(a)-torch.fft.rfft(wrong)).abs().max())
    assert error>1 and torch.equal(a,b)
    return dict(inputs=values,wrong_first=wrong[0].tolist(),error=error)

def geometry():
    # Two invariant scalar paths: scalar x scalar and the dot product.
    names=['0e+1o','0e+1o','0e']
    desc=cue.descriptors.fully_connected_tensor_product(*(cue.Irreps('O3',s)for s in names))
    op=desc.polynomial.operations[0][1]
    paths=[dict(segments=list(p.indices),coeff=p.coefficients.tolist(),
                nonzero=int(np.count_nonzero(p.coefficients)))for p in op.paths]
    a=np.array([[2.,1.,2.,3.]])
    b=np.array([[5.,1.,2.,3.]])
    w=np.array([[1.,2.]])
    rot=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    def turn(z):return np.concatenate((z[:,:1],z[:,1:]@rot.T),axis=1)
    def evaluate(x,y):return float(desc(w,x,y)[0].item())
    y=evaluate(a,b)
    expected=2*5/math.sqrt(2)+2*14/math.sqrt(6)
    assert math.isclose(y,expected,abs_tol=1.e-12)
    turned=evaluate(turn(a),turn(b))
    assert math.isclose(turned,y,abs_tol=1.e-12)
    # Both correctly rotated inputs but the producer confuses scalar and x-vector component.
    swap=lambda x:x[:,[1,0,2,3]].copy()
    stale=[evaluate(swap(a),swap(b)),evaluate(swap(turn(a)),swap(turn(b)))]
    assert not math.isclose(*stale)
    return dict(cue=cue.__version__,irreps=names,paths=paths,expected=expected,actual=y,
                rotated=turned,wrong=stale)

if __name__=='__main__':
    torch.set_num_threads(1)
    data=dict(fft=fft(),geometry=geometry())
    with Path(sys.argv[1]).open('x')as f:json.dump(data,f,indent=2)
    print(data)
