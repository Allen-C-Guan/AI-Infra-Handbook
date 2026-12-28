"""Schedules operate on [fields,x,y,z] or [fields,x,y,k,real_or_imag]."""
from layout import *
from world import *
from torch.autograd.function import once_differentiable

class Teams:
    def __init__(self,r):
        self.rank=r
        self.a,self.b=divmod(r,2)
        self.groups={tuple(range(4)):dist.group.WORLD}
        for group in ((0,1),(2,3),(0,2),(1,3)):
            handle=dist.new_group(list(group))
            if r in group:self.groups[group]=handle
        for g,pg in self.groups.items():assert g.index(r)==dist.get_rank(pg)

def send(x,g,s,n,pad):
    out=x.new_empty(sum(n))
    if pad:dist.all_to_all_single(out,x,group=g)
    else:dist.all_to_all_single(out,x,list(n),list(s),group=g)
    return out

class Shuffle(t.autograd.Function):
    @staticmethod
    def forward(ctx,x,g,s,n,pad):
        ctx.params=(g,n,s,pad)
        return send(x,g,s,n,pad)
    @staticmethod
    @once_differentiable
    def backward(ctx,dy):
        return send(dy.contiguous(),*ctx.params),None,None,None,None

class Move:
    def __init__(self,team,hop,channels,real=False,pad=False):
        self.p=hop.plan(team.rank,pad)
        self.group=team.groups[hop.group]
        self.tail=()if real else (2,)
        u=channels*prod(self.tail)
        self.u=u
        self.fields=channels
        self.hop=hop
        self.pad=pad
        self.sizes=[tuple(u*v for v in self.p[name]) for name in ('send','recv')]
        self.shapes=[(channels,*z,*self.tail) for z in self.p['pieces']]
    def __call__(self,x):
        p=self.p
        assert x.shape==(self.fields,*p['source'],*self.tail)
        pieces=x.split(p['cuts'],1+p['split'])
        parts=[]
        for slot,tile in zip(self.sizes[0],pieces):
            flat=tile.contiguous().view(-1)
            if slot>flat.numel():flat=t.cat((flat,flat.new_zeros(slot-flat.numel())))
            parts.append(flat)
        tx=t.cat(parts)
        args=(self.group,*self.sizes,self.pad)
        rx=Shuffle.apply(tx,*args)if tx.requires_grad else send(tx,*args)
        take=rx.split(self.sizes[1])
        slabs=[u[:prod(shape)].reshape(shape)for u,shape in zip(take,self.shapes)]
        return t.cat(slabs,1+p['join'])
    def describe(self):
        p=self.p
        return dict(group=p['group'],source=p['source'],dest=p['dest'],split=p['split'],join=p['join'],
            send=self.sizes[0],recv=self.sizes[1],fields=self.fields,unit=prod(self.tail),fixed=self.pad,
            remote=p['remote']*self.u*4,useful=p['useful']*self.u*4)

def local_fft(v,axis,back=False):
    fn=t.fft.ifft if back else t.fft.fft
    # Move a complete line, including the real/imag pair, before interpreting the complex view.
    a=v.movedim(axis+1,-2).contiguous()
    z=fn(t.view_as_complex(a),dim=-1)
    return t.view_as_real(z).movedim(-2,axis+1).contiguous()

def zero_fill(v,k):
    extra=k-v.size(3)
    if not extra:return v
    return t.cat((v,v.new_zeros((*v.shape[:3],extra,2))),dim=3)

class Recipe:
    """Pencils or x slabs. External data may already be in the native x-slab distribution."""
    def __init__(self,team,shape,n=1,mode='pencil',cut=None,native=False):
        self.r=r=team.rank
        self.a,self.b=team.a,team.b
        self.shape=shape
        x,y,z=shape
        self.k=z//2+1
        k=self.keep=self.k if cut is None else cut
        assert 2<=k<=self.k
        self.n=n;self.mode=mode;self.native=native
        self.pencil=mode in ('pencil','pad')
        assert self.pencil or mode=='slab'
        self.into=self.outof=None
        if native or not self.pencil:
            assert x%4==0
            front=Hop(owner(r)[0],0,1,(x//2,y,z))
            if self.pencil==native:  # external x slabs vs internal pencils, or the reverse
                h=front.reverse()if native else front
                self.into=Move(team,h,n,True)
                self.outof=Move(team,h.reverse(),n,True)
        if self.pencil:
            p,q=pencils(shape,r,k)
            self.p=Move(team,p,n,pad=mode=='pad')
            self.pr=Move(team,p.reverse(),n,pad=mode=='pad')
            self.box=(slice(None),part(y,team.a),part(k,team.b))
        else:
            q=Hop(tuple(range(4)),1,0,(x,y,k))
            self.box=(slice(None),part(y,r,4),slice(None))
        self.q=Move(team,q,n,pad=mode=='pad')
        self.qr=Move(team,q.reverse(),n,pad=mode=='pad')
        self.physical=(part(x,r,4),slice(None),slice(None))if native else (part(x,team.a),part(y,team.b),slice(None))
        self.spatial_spectrum=(self.physical[0],self.physical[1],slice(None))
    def spatial(self,x):return x[(slice(None),*self.physical)].contiguous()
    def spectrum(self,x):return x[(slice(None),*self.box)].contiguous()
    def forward(self,x):
        if self.into:x=self.into(x)
        v=t.view_as_real(t.fft.rfft(x,dim=3))[:,:,:,:self.keep]
        if self.pencil:v=self.p(v)
        y=local_fft(v,1)
        return local_fft(self.q(y),0)
    def inverse(self,h):
        y=self.qr(local_fft(h,0,True))
        z=local_fft(y,1,True)
        if self.pencil:z=self.pr(z)
        out=t.fft.irfft(t.view_as_complex(zero_fill(z,self.k)),n=self.shape[-1],dim=-1)
        if self.outof:out=self.outof(out)
        return out
    def restore(self,f):
        assert self.pencil and not self.native
        return self.pr(self.qr(f))
    def resume(self,f):return self.q(self.p(f))
    def itinerary(self,extra=False):
        pre=([self.into]if self.into else [])+([self.p]if self.pencil else [])+[self.q]
        tail=[self.qr]+([self.pr]if self.pencil else [])+([self.outof]if self.outof else [])
        return [m.describe()for m in pre+((tail+pre)if extra else [])+tail]
