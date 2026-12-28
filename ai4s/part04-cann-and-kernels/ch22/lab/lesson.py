"""Algebraic controls. No accelerator needed."""
from spectral import *
from plans import toy

def pulse(n,j=1):
    x=t.zeros(n,dtype=t.float64);x[j]=1;return x

def mathcase(n):
    c=n//2+1
    x=pulse(n)
    f=t.fft.rfft(x)
    shortened=t.fft.irfft(f)
    g=t.complex(t.arange(1,c+1,dtype=x.dtype),t.arange(c,0,-1,dtype=x.dtype))
    u=x.detach().requires_grad_()
    dr=t.autograd.grad(t.fft.rfft(u,norm='ortho'),u,g)[0]
    padded=t.cat((g,g.new_zeros(n-c)))
    wanted=t.fft.ifft(padded,norm='ortho').real
    h=f.detach().requires_grad_()
    di=t.autograd.grad(t.fft.irfft(h,n=n,norm='ortho'),h,x)[0]
    h2=t.fft.rfft(x,norm='ortho')
    correct=h2.clone();correct[1:1+n-c]*=2
    t.testing.assert_close(di,correct);t.testing.assert_close(dr,wanted)
    t.testing.assert_close(t.fft.irfft(f,n=n),x)
    im=t.zeros(c,dtype=t.complex128);im[-1]=1j
    return dict(n=n,f=t.view_as_real(f).tolist(),default=shortened.tolist(),
                wrong_scale=t.fft.irfft(f,n=n,norm='ortho').tolist(),
                g=t.view_as_real(g).tolist(),dr=dr.tolist(),
                di=t.view_as_real(di).tolist(),ratios=(abs(di)/abs(h2)).tolist(),
                wrong_dr=diff(t.fft.irfft(g,n=n,norm='ortho'),dr,None),
                imaginary=t.fft.irfft(im,n=n).tolist())

def axiscase():
    x=t.stack((pulse(9),pulse(9,2),pulse(9,4)))
    # Last axis belongs to the sample. Permute batch with the signal axis.
    wrong=t.fft.irfft(t.fft.rfft(x,dim=-1),n=3,dim=0)
    u=t.fft.rfft(x.t(),dim=0)
    right=t.fft.irfft(u,n=9,dim=0).t()
    # A square plane lets a frequency axis be silently misidentified.
    p=t.zeros(5,5,dtype=t.float64);p[1,2]=1
    f=t.fft.rfftn(p,dim=(0,1))
    good=t.fft.irfftn(f,s=(5,5),dim=(0,1))
    bad=t.fft.irfftn(f.t(),s=(5,5),dim=(1,0))
    t.testing.assert_close(good,p);t.testing.assert_close(right,x)
    assert bad.shape==good.shape and not t.allclose(good,bad)
    return dict(one_axis=list(wrong.shape),start=list(p.shape),fshape=list(f.shape),good=good.tolist(),
                bad=bad.tolist(),column=t.view_as_real(f[:,0]).tolist())

def lesson():
    checks={}
    for n,m in ((8,5),(9,5),(8,1),(17,4),(16,7)):
        q=batch(n,m,b=2,c=3,o=2).move(dtype=t.float64)
        r=correct(q);tab=basis(n,m,dtype=t.float64)
        jobs={'native':lambda a:layer(a,'native'),'view':layer,'short':lambda a:layer(a,'view','short'),
              'block':lambda a:layer(a,'block'),'partial':lambda a:partial(a,tab),
              'pblock':lambda a:partial(a,tab,'block')}
        results={k:audit(q,fn,r,prefix=k in ('partial','pblock'))for k,fn in jobs.items()}
        assert max(v[0] for z in results.values()for v in z.values())<1e-11
        checks[f'{n}_{m}']=results
    # A directional derivative uses all inputs, with no FFT in the tested forward.
    q=batch(9,5,b=2,c=2,o=2).move(dtype=t.float64)
    tab=basis(9,5,dtype=t.float64)
    def run(x,w,v):
        return partial(Inputs(x,w,v,q.h),tab,'block')[0]
    grad=t.autograd.gradcheck(run,q.leaves()[:3],fast_mode=False)
    a=t.arange(48,dtype=t.float64).view(2,3,4,2)
    v=t.view_as_complex(a);b=v.permute(2,0,1);u=b.contiguous()
    odd=t.arange(17,dtype=t.float64)[1:].view(8,2)
    try:t.view_as_complex(odd)
    except RuntimeError as e:why=str(e)
    else:raise AssertionError('odd offset')
    p=t.fft.fft(pulse(4));p2=p.clone();p2[1]=0
    return dict(points={n:mathcase(n)for n in (4,8,9)},plane=axiscase(),cache=toy(),
                deleted=t.view_as_real(t.fft.ifft(p2)).tolist(),gradcheck=grad,checks=checks,
                views=[stamp(r) for r in (a,v,b,u,odd)],bad_offset=why,
                shares=[r.data_ptr()==a.data_ptr()for r in (v,b,u)])
if __name__=='__main__':
    save(sys.argv[1],lesson())
