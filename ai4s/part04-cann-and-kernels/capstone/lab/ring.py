"""Volume IV. A fixed shared geometry, but the fraction and filter can be learned."""
from reference import *
lab=Path(__file__).resolve().parents[2]/'ch26'/'lab'
sys.path.insert(0,str(lab))
from clocks import timing,profile,info,sha,setup,load,save
from fan import Boundary,open_fan
from collections import Counter
from dataclasses import dataclass

@dataclass(frozen=True)
class Topology:
    base:tuple
    n:int
    def __post_init__(self):
        if type(self.base)!=tuple:raise TypeError('immutable cell tuple')
        validate(self.base,self.n,t.full((len(self.base),),.5))
    @property
    def p(self):return len(self.base)
    def edges(self,like,ordered):
        p,n=self.p,self.n
        # Construct the order on the host before any data-dependent device work.
        d=[*self.base,*[(i+1)%n for i in self.base]]
        order=list(range(2*p))
        if ordered:order.sort(key=d.__getitem__)
        c=Counter(d)
        ptr=[0]
        for i in range(n):ptr.append(ptr[-1]+c[i])
        def ids(v):return t.tensor(v,dtype=t.long,device=like.device)
        return (ids([j%p for j in order]),ids([d[j]for j in order]),ids(d),
                ids(order) if ordered else None,tuple(ptr))
    def dense(self,like):
        # Only the two neighbors of each sensor are nonzero. Prebuild the two masks.
        _,_,a,b=neighbors(self.base,self.n,like.dtype)
        return a.contiguous().to(like.device),b.contiguous().to(like.device)
    def taps(self,like):
        j=t.arange(self.n)
        return ((j[:,None]-j[None,:])%self.n).flatten().to(like.device)

def fft(x):
    return t.view_as_real(t.fft.rfft(x,dim=-1,norm='backward'))

def spectral(u,spectrum):
    v=fft(u.transpose(1,2).contiguous())
    x,y=v.unbind(-1);a,b=spectrum.unbind(-1)
    pair=t.stack((x*a-y*b,y*a+x*b),dim=-1)
    return t.fft.irfft(t.view_as_complex(pair),n=u.shape[1],dim=-1,norm='backward').transpose(1,2)

def storage(q):
    objects={}
    def take(a):
        if isinstance(a,(tuple,list)):
            for x in a:take(x)
        elif isinstance(a,t.Tensor):
            s=a.untyped_storage();objects.setdefault(s.data_ptr(),s.nbytes())
    take(q)
    return sum(objects.values())

class Route:
    def __init__(self,name,topo,like,on_device=False):
        self.name=name;self.topo=topo
        self.page=name.startswith('page')
        self.sec=name.endswith('fft')
        self.byedge=name.startswith(('edge','page','sorted'))
        if name not in methods(topo,like.shape[-1]):raise ValueError('outside route')
        if name=='lag':
            # K[r,s] = h[(r-s)%n]. Only three offsets are possible for each sensor pair.
            where=like.device if on_device else 'cpu'
            j=t.tensor(topo.base,device=where)
            step=j[:,None]-j[None,:]
            offsets=t.tensor([-1,0,1],device=where)[:,None,None]
            self.prep=((step[None]+offsets)%topo.n).flatten().to(like.device)
            self.index=None
            return
        self.prep=topo.edges(like,self.page or name.startswith('sorted'))if self.byedge else topo.dense(like)
        self.index=None if self.sec else topo.taps(like)
    def form(self,a,h):
        if a.shape!=(self.topo.p,)or h.shape!=(self.topo.n,):raise ValueError('shape')
        if self.name=='lag':
            p=self.topo.p
            minus,same,plus=h.index_select(0,self.prep).view(3,p,p).unbind(0)
            ai=a[:,None]
            left=1-a
            return ((1-ai)*(left*same+a*minus)+ai*(left*plus+a*same),)
        if self.byedge:
            src,d,raw,order,ptr=self.prep
            w=t.cat((1-a,a))
            ordered=w if order is None else w.index_select(0,order)
            A=src,d,raw,ptr,ordered[:,None],w[:,None]
        else:
            left,right=self.prep
            A=left*(1-a)+right*a
        H=fft(h)if self.sec else h.index_select(0,self.index).view(len(h),len(h))
        if self.name=='one':return (A.T@(H@A),)
        if self.name=='two':return (A.T,H@A)
        return A,H
    def evaluate(self,x,descriptor,nonlinear=False):
        n=self.topo.n;p=self.topo.p
        b,p0,c=x.shape
        if p0!=p:raise ValueError('sensor count')
        if self.name in ('one','lag','two'):
            if self.name!='two':
                if nonlinear:raise ValueError('cannot cross nonlinear stage with this descriptor')
                return descriptor[0]@x
            z=descriptor[1]@x
            return descriptor[0]@(z.tanh()if nonlinear else z)
        A,H=descriptor
        if self.byedge:
            src,d,raw,ptr,ordered,w=A
            e=x.index_select(1,src)*ordered
            if self.page:
                if c!=37 or x.dtype!=t.float32 or not 1<=b<=4096:raise ValueError('narrow page')
                u=Boundary.apply(e.contiguous().view(-1,c),d,ptr,'fan').view(b,n,c)
            else:
                u=x.new_zeros(b,n,c).index_add_(1,d,e)
        else:u=A@x
        z=spectral(u,H)if self.sec else H@u
        if nonlinear:z=z.tanh()
        if self.byedge:
            both=z.index_select(1,raw)*w
            return both[:,:p]+both[:,p:]
        return A.T@z

def methods(topo,c):
    labels=['edge','edge_fft','sorted','factor','factor_fft','two','one']
    if (topo.n,topo.p,c)==(8,70,37):labels+=['page','page_fft']
    # Bound the size of the 3*p*p int64 index in the prototype.
    if topo.p<=256:labels.append('lag')
    return labels

def convert(q,dev,dt=t.float32):
    return (q[0],*(a.to(dev,dt)for a in q[1:]))
def family(inputs,name,task):
    # fresh starts with a validated host topology, fractions and values on the device.
    base,a,h,x,g=inputs
    topo=Topology(base,len(h))
    if task=='fresh':
        def fresh():
            r=Route(name,topo,x)
            return (r.evaluate(x,r.form(a,h)),)
        return fresh
    r=Route(name,topo,x)
    if task=='infer':
        op=r.form(a,h)
        # The immutable host topology stays. The device cache keeps only its evaluator data.
        r.prep=r.index=None
        return lambda:(r.evaluate(x,op),)
    if task=='train':
        a,h,x=(v.detach().requires_grad_()for v in (a,h,x))
        def step():
            op=r.form(a,h)
            y=r.evaluate(x,op)
            return (y,*t.autograd.grad(y,(x,a,h),g))
        return step
    raise KeyError(task)
def delta(found,reference):
    x=found.detach().cpu().double()
    assert x.shape==reference.shape and x.isfinite().all()
    return float((x-reference).abs().max())
def check(outputs,r,train):
    keys=['y','dx','da','dh'] if train else ['y']
    out={}
    for v,k in zip(outputs,keys,strict=True):
        target=r[k]
        d=delta(v,target)
        bound=2e-5*(1+float(target.abs().max()))
        if v.dtype==t.float64:bound=1.e-10
        assert d<=bound,(k,d,bound)
        out[k]=[d,bound]
    return out
