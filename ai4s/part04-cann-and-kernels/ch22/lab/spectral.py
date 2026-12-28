"""One real spectral layer. Dimension order (batch, channel, physical sample)."""
from clocks import *

class Inputs(NamedTuple):
    x:t.Tensor
    w:t.Tensor
    local:t.Tensor
    h:t.Tensor
    def move(self,device='cpu',dtype=t.float32):
        return Inputs(*(v.to(device=device,dtype=dtype)for v in self))
    def leaves(self):
        return Inputs(*(v.detach().requires_grad_()for v in self[:3]),self.h)
    def records(self):
        return [dict(summary=info(v),layout=stamp(v))for v in self]

def batch(n=512,m=16,b=8,c=16,o=16,frame=0):
    if not 1<=m<=n//2+1:raise ValueError("stored mode count")
    def draw(shape,seed):
        return t.randn(shape,generator=t.Generator().manual_seed(seed))*.25
    return Inputs(draw((b,c,n),620+frame),draw((m,c,o,2),627),
                  draw((o,c),631),draw((b,o,n),677+frame))

def interleave(x):
    return x.permute(2,0,1).contiguous().permute(1,2,0)

def reference(q):
    # Independent complex contraction in double precision on the CPU.
    x,w,v,h=q
    f=t.fft.rfft(x,norm='ortho')
    m=w.size(0);z=t.einsum('bck,kco->bok',f[:,:,:m],t.view_as_complex(w))
    y=t.fft.irfft(z,n=x.size(2),norm='ortho')+t.einsum('oc,bcn->bon',v,x)
    return y,f,t.view_as_real(z)

def transform(x):return t.view_as_real(t.fft.rfft(x,norm='ortho'))

def separate(a,w):
    r,i=a.unbind(-1);u,v=w.unbind(-1)
    return t.stack((t.bmm(r,u)-t.bmm(i,v),t.bmm(r,v)+t.bmm(i,u)),dim=-1)

def pack(w):
    u,v=w.unbind(-1)
    return t.cat((t.cat((u,v),2),t.cat((-v,u),2)),1).contiguous()

def block(a,p):
    both=t.cat(a.unbind(-1),dim=-1)
    b=t.bmm(both,p)
    return t.stack(b.chunk(2,dim=-1),dim=-1)

def mix(f,w,method,ready=None):
    m=w.size(0)
    if method=='wide':a=f.permute(2,0,1,3).contiguous()[:m]
    else:a=f[:,:,:m].permute(2,0,1,3)
    if method=='narrow':a=a.contiguous()
    if method=='native':
        z=t.bmm(t.view_as_complex(a),t.view_as_complex(w))
        r=t.view_as_real(z)
    elif method=='block':r=block(a,pack(w) if ready is None else ready)
    else:
        if method not in ('wide','narrow','view'):raise ValueError(method)
        r=separate(a,w)
    return r.permute(1,2,0,3)

def restore(z,n,kind='pad'):
    b,o,m,_=z.shape
    if kind=='pad':
        z=t.cat((z,z.new_zeros((b,o,n//2+1-m,2))),dim=2)
    elif kind=='short':z=z.contiguous()
    else:raise ValueError(kind)
    return t.fft.irfft(t.view_as_complex(z),n=n,norm='ortho')

def local(x,v):return t.matmul(v,x)

def layer(q,method='view',kind='pad',ready=None):
    x,w,v,h=q
    if ready is not None and (method!='block' or w.requires_grad):
        raise ValueError('prepack only for fixed block weights')
    f=transform(x)
    z=mix(f,w,method,ready)
    y=restore(z,x.size(-1),kind)+local(x,v)
    return y,f,z

def basis(n,m,dev='cpu',dtype=t.float32):
    # Q has rows cos and -sin. Exclude the mirrored copy of DC and of even Nyquist.
    assert 1<=m<=n//2+1
    j=t.arange(n,dtype=t.float64);k=t.arange(m,dtype=t.float64)
    a=(2*math.pi/n)*k[:,None]*j[None,:]
    rows=t.stack((a.cos(),-a.sin()),dim=1)/math.sqrt(n)
    scale=t.full((m,),2.,dtype=t.float64);scale[0]=1
    if n%2==0 and m==n//2+1:scale[-1]=1
    return (rows.flatten(0,1).t().contiguous().to(dev,dtype),
            (rows*scale[:,None,None]).flatten(0,1).to(dev,dtype))

def project(x,table):
    b,c,n=x.shape
    return (x.reshape(b*c,n)@table).view(b,c,-1,2)

def partial(q,tables,method='view',ready=None):
    x,w,v,h=q
    if ready is not None and (method!='block'or w.requires_grad):raise ValueError('fixed weights only')
    f=project(x,tables[0]);z=mix(f,w,method,ready)
    b,o,m,_=z.shape
    y=(z.reshape(b*o,m*2)@tables[1]).view(b,o,-1)+local(x,v)
    return y,f,z

def train(q,fn):
    a=q.leaves()
    y=fn(a)[0]
    return (y,*t.autograd.grad(y,a[:3],a.h))

def correct(q):
    a=q.move(dtype=t.float64).leaves()
    y,f,z=reference(a)
    return (y,t.view_as_real(f),z,*t.autograd.grad(y,a[:3],a.h))

def audit(q,fn,ref,*,prefix=False,grad=True):
    a=q.leaves()if grad else q
    y,f,z=fn(a)
    r,s,v,*g=ref
    if prefix:s=s[:,:,:f.size(2)]
    checks=dict(y=diff(y,r),spectrum=diff(f,s),mixed=diff(z,v))
    if grad:
        for name,j,k in zip(('dx','dw','dlocal'),t.autograd.grad(y,a[:3],a.h),g,strict=True):
            checks[name]=diff(j,k)
    return checks
