"""A one-dimensional spectral layer. Use the output length and test complex gradients."""
from observe import *
def layout(x):
    return dict(shape=list(x.shape),steps=list(x.stride()),dense=x.is_contiguous(),
                offset=x.storage_offset(),bytes=nbytes(x),owner=x.untyped_storage().nbytes())
def route(x,w,kind,omit=False):
    n=x.shape[-1]
    z=t.fft.rfft(x,norm='ortho')
    keep=z[:,:,:len(w)].permute(2,0,1)
    if kind=='explicit':keep=keep.contiguous()
    if kind=='packed':keep=z.transpose(1,2).contiguous()[:,:len(w)].transpose(0,1)
    y=t.bmm(keep,w).permute(1,2,0)
    out=t.nn.functional.pad(y,(0,z.size(-1)-len(w)))
    return t.fft.irfft(out,n=None if omit else n,norm='ortho')
def oracle(x,w):
    n=x.size(-1)
    z=t.fft.rfft(x,norm='ortho')[:,:,:len(w)]
    y=t.einsum('bck,kco->bok',z,w)
    return t.fft.irfft(y,n=n,norm='ortho')
def run(n):
    rng=t.Generator().manual_seed(553+n)
    r=lambda *s:t.randn(*s,generator=rng,dtype=t.float64)
    x=r(8,12,n).requires_grad_()
    b=r(9,12,7,2).requires_grad_()
    w=t.view_as_complex(b)
    g=r(8,7,n)
    z=t.fft.rfft(x,norm='ortho')
    trunc=z[:,:,:len(w)]
    h=trunc.permute(2,0,1)
    out=dict(n=n,input=layout(x),spectrum=layout(z),window=layout(trunc),ordered=layout(h),weight=layout(w))
    def diff(y):
        dx,dw=t.autograd.grad((y*g).sum(),(x,b))
        return y.detach(),dx,dw
    truth=diff(oracle(x,w))
    out['paths']={}
    for k in ('explicit','view'):
        y=diff(route(x,w,k))
        check=compare(y,truth,1e-10,1e-11)
        def job():return t.bmm(h.contiguous()if k=='explicit'else h,w)
        with t.no_grad():
            job()
            raw,alloc=profile(job,'bmm_'+k)
        assert t.allclose(raw,t.einsum('kbc,kco->kbo',h,w))
        out['paths'][k]=dict(errors=check,operand=layout(h.contiguous()if k=='explicit'else h),alloc=alloc)
    def arrange():return z.transpose(1,2).contiguous()[:,:len(w)].transpose(0,1)
    with t.no_grad():
        ready=arrange()
        goal=t.einsum('kbc,kco->kbo',h,w)
        for kind,job in [('ready',lambda:t.bmm(ready,w)),('charged',lambda:t.bmm(arrange(),w))]:
            v,mem=profile(job,'bmm_'+kind)
            assert t.allclose(v,goal)
            out['paths'][kind]=dict(operand=layout(ready),alloc=mem)
    out['packed_grad']=compare(diff(route(x,w,'packed')),truth,1e-10,1e-11)
    split={}
    with t.no_grad():
        for bs in [4,5,8]:
            v,mem=profile(lambda:t.bmm(h[:,:bs],w),f'batch{bs}')
            assert t.allclose(v,goal[:,:bs])
            split[bs]=dict(product=bs*w.size(1)*w.size(2),alloc=mem)
    out['threshold']=split
    out['implicit']=list(route(x,w,'view',True).shape)
    dx,db=r(*x.shape),r(*b.shape)
    def objective(eps):
        return float((route(x.detach()+eps*dx,t.view_as_complex(b.detach()+eps*db),'view')*g).sum())
    eps=1e-5
    fd=(objective(eps)-objective(-eps))/(2*eps)
    derivative=float((dx*truth[1]).sum()+(db*truth[2]).sum())
    assert abs(fd-derivative)<1e-6
    out.update(directional=derivative,fd=fd)
    return out
def failure():
    a=t.arange(24,dtype=t.float32)
    z={}
    for k,b in [('last',a.view(2,12).T),('outer',a.as_strided((7,2),(3,1))),('odd',a[1:17].view(8,2))]:
        try:t.view_as_complex(b)
        except RuntimeError as e:z[k]=dict(layout=layout(b),error=str(e))
        else:raise AssertionError
        # contiguous() can preserve the odd offset.
        assert t.view_as_complex(b.clone(memory_format=t.contiguous_format)).numel()==len(b)
    return z
if __name__=='__main__':
    t.set_num_threads(1)
    z=dict(failures=failure(),runs=[run(n) for n in [36,37,53]])
    save(sys.argv[1],z)
    print([[v['alloc']['peak'] for v in r['paths'].values()]for r in z['runs']])
