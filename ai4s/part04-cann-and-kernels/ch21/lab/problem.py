"""The one-layer contract. Keep original edge identities even when coefficients cancel."""
from clocks import *

class Problem(NamedTuple):
    x:t.Tensor
    s:t.Tensor
    d:t.Tensor
    w:t.Tensor
    dy:t.Tensor
    def on(self,device):
        return Problem(*(z.to(device) for z in self))
    def stamp(self):
        return {k:info(u)for k,u in self._asdict().items()}

def toy(dtype=t.float64):
    return Problem(t.tensor([[1,4],[2,1],[5,-1],[6,7],[3,9]],dtype=dtype),
        t.tensor([2,0,2,1,1,3,1]),t.tensor([1,2,1,1,3,2,3]),
        t.tensor([1,3,-2,4,5,-1,-5],dtype=dtype),
        t.arange(-3,7,dtype=dtype).view(5,2))

def mesh(n=4096,f=37,frame=0,pattern=0):
    if n<128 or n%16 or f<=0:raise ValueError('shape')
    # Keep one isolated receiver in every sixteen. Eight messages per active receiver.
    base=np.arange(n,dtype=np.int64)
    d=np.repeat(base[base%16!=0],8)
    offsets=np.array([-33,-32,-1,1,32,33,1,-1],dtype=np.int64)
    s=(d+np.tile(offsets,len(d)//8)+pattern)%n
    p=np.random.default_rng(2101).permutation(len(s))
    gen=np.random.default_rng(1220+frame)
    def data(shape):
        return t.from_numpy(gen.integers(-4,5,size=shape,dtype='int16').astype('float32')/4)
    return Problem(data((n,f)),t.from_numpy(s[p]),t.from_numpy(d[p]),data((len(s),)),data((n,f)))

def validate(q):
    x,s,d,w,h=q
    if x.device.type!='cpu' or x.ndim!=2 or x.shape!=h.shape or x.numel()==0:raise ValueError('node table')
    if s.ndim!=1 or s.shape!=d.shape or w.shape!=s.shape:raise ValueError('edges')
    if s.dtype!=t.long or d.dtype!=t.long or x.dtype!=h.dtype or x.dtype!=w.dtype:raise ValueError('dtype')
    if len(x)**2>2**63:raise OverflowError('64-bit row-major coordinate')
    for a in [s,d]:
        if a.numel() and (a.min()<0 or a.max()>=len(x)):raise ValueError('edge endpoint')
    if not all(t.isfinite(v).all()for v in (x,w,h)):raise ValueError('finite fixture only')

def gold(q):
    """NumPy float64 adjoint. Separate from torch sparse and torch indexing implementations."""
    validate(q)
    x,s,d,w,h=(z.detach().numpy()for z in q)
    x=x.astype(np.float64);h=h.astype(np.float64);w=w.astype(np.float64)
    m=x[s]-x[d];y=np.zeros_like(x);gx=np.zeros_like(x)
    np.add.at(y,d,m*w[:,None])
    b=h[d]*w[:,None]
    np.add.at(gx,s,b);np.add.at(gx,d,-b)
    gw=(m*h[d]).sum(axis=1)
    return tuple(t.from_numpy(u).to(q.x.dtype)for u in (y,gx,gw))

def edges(x,s,d,w,mode='view'):
    if mode=='row':
        m=(x.index_select(0,s)-x.index_select(0,d))*w[:,None]
        return t.zeros_like(x).index_add_(0,d,m)
    if mode not in ('view','mixed'):raise ValueError(mode)
    dst=d[:,None].expand(-1,x.size(1))
    if mode=='view':
        delta=x.gather(0,s[:,None].expand_as(dst))-x.gather(0,dst)
    else:delta=x.index_select(0,s)-x.index_select(0,d)
    return t.zeros_like(x).scatter_add_(0,dst,delta*w[:,None])

def run(fn,q):
    x=q.x.detach().requires_grad_();w=q.w.detach().requires_grad_()
    y=fn(x,w)
    return (y,*t.autograd.grad(y,(x,w),q.dy))
