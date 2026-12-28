"""A manufactured scalar diffusion problem. Independent analytic averages and array stencils."""
import torch as t
import math,hashlib,json
from pathlib import Path
from typing import NamedTuple
PROTOCOL=Path(__file__).with_name('protocol.json')
def digest(x):
    if isinstance(x,t.Tensor):x=x.detach().cpu().contiguous().view(-1).view(t.uint8).numpy().tobytes()
    elif not isinstance(x,bytes):x=json.dumps(x,sort_keys=True,allow_nan=False).encode()
    return hashlib.sha256(x).hexdigest()
assert digest(PROTOCOL.read_bytes())=='c6495a4e5d38df46a580391c079ce49e338b5422500ae812a0f9e20c972cae7e'
cfg=json.loads(PROTOCOL.read_text());DT=cfg['dt']
def axis(n,a):
    u=t.arange(n+1,dtype=t.double)/n
    edges=u+a*(2*math.pi*u).sin()/(2*math.pi)
    return edges,edges.diff(),(edges[:-1]+edges[1:])*.5
def factors(n=1,stretch=.12):
    return axis(8*n,stretch),axis(6*n,-.10)
def mode(order=1,n=1,stretch=.12):
    (x,dx,_),(y,dy,_)=factors(n,stretch)
    def mean(f,d,k):return (k*math.pi*f).sin().diff()/(k*math.pi*d)
    return mean(y,dy,1)[:,None]*mean(x,dx,order)[None,:]
def analytic(n=1,order=1,amplitude=.75,stretch=.12):
    time=t.arange(32*n*n+1,dtype=t.double)*DT/(n*n)
    decay=(-math.pi**2*(order**2+1)*time).exp()
    return .5+amplitude*decay[:,None,None]*mode(order,n,stretch)

def array_context(n=1,stretch=.12):
    (_,dx,cx),(_,dy,cy)=factors(n,stretch)
    return dy[:,None]/cx.diff(),dx[None,:]/cy.diff()[:,None],DT/(n*n)/(dy[:,None]*dx)
def array_step(x,context):
    # Last two axes are [y,x]. No edge lists or graph reductions in this reference.
    gx,gy,inv=context
    a=(x[...,1:]-x[...,:-1])*gx
    b=(x[...,1:,:]-x[...,:-1,:])*gy
    net=t.zeros_like(x)
    net[...,:-1]+=a;net[...,1:]-=a
    net[...,:-1,:]+=b;net[...,1:,:]-=b
    return x+net*inv
def array_path(x,n=1,steps=None):
    z=array_context(n);out=[]
    for _ in range(steps or 32*n*n):
        x=array_step(x,z)
        out.append(x)
    return t.stack(out)
def refine():
    rows=[]
    for n in (1,2,4):
        a=analytic(n);x=array_path(a[0],n)
        area=DT/n**2/array_context(n)[2]
        err=x-a[1:]
        rows.append([8*n,6*n,len(x),err.abs().max().item(),float((area*err[-1]**2).sum().sqrt()),
                     float(((x-a[0])*area).sum((-2,-1)).abs().max())])
    return rows

class Graph(NamedTuple):
    a:t.Tensor
    b:t.Tensor
    dst:t.Tensor
    geom:t.Tensor
    ratio:t.Tensor
    inv:t.Tensor
    slots:t.Tensor
    order:t.Tensor
    lengths:t.Tensor
def topology(n,src,dst):
    if type(n)!=int or n<=0 or len(src)!=len(dst):raise ValueError('edge count')
    if any(type(i)!=int or not 0<=i<n for i in src+dst):raise ValueError('endpoint')
    buckets=[[]for _ in range(n)]
    for j,v in enumerate(src+dst):buckets[v].append(j)
    limit=max(map(len,buckets))
    count=2*len(src)
    idx=t.tensor(src+dst,dtype=t.long)
    order=t.tensor([j for row in buckets for j in row],dtype=t.long)
    sizes=t.tensor(list(map(len,buckets)),dtype=t.long)
    slots=(t.tensor([row+[count]*(4-len(row))for row in buckets],dtype=t.long)
           if limit<=4 else t.empty((n,0),dtype=t.long))
    return idx,slots,order,sizes
def mesh(stretch=.12):
    (_,dx,cx),(_,dy,cy)=factors(1,stretch)
    src=[];dst=[];ratios=[];areas=[]
    for j in range(6):
        for i in range(8):
            k=8*j+i
            areas.append(dx[i]*dy[j])
            if i<7:
                src.append(k);dst.append(k+1);ratios.append(dy[j]/(cx[i+1]-cx[i]))
            if j<5:
                src.append(k);dst.append(k+8);ratios.append(dx[i]/(cy[j+1]-cy[j]))
    idx,slots,order,sizes=topology(len(areas),src,dst)
    weight=t.stack(ratios);inv=DT/t.stack(areas)
    load=t.zeros_like(inv).index_add_(0,idx,t.cat((weight,weight)))
    if (inv*load*1.2).max()>1:raise ValueError('unstable explicit step')
    return Graph(t.tensor(src),t.tensor(dst),idx,weight,weight-1.,inv,slots,order,sizes)

def cast(g,dev,dtype):
    return Graph(*(x.to(device=dev,dtype=dtype if x.is_floating_point()else x.dtype)for x in g))
def identity(g):
    return digest({name:digest(tensor)for name,tensor in g._asdict().items()})
def reduce_net(u,g,path):
    values=t.cat([u,-u],1)
    if path=='index':return u.new_zeros((u.shape[0],g.inv.numel())).index_add(1,g.dst,values)
    if path=='slots':
        if g.slots.shape[1]!=4:raise ValueError('degree')
        padded=t.cat((values,u.new_zeros((len(u),1))),1)
        return padded.index_select(1,g.slots.flatten()).reshape(len(u),-1,4).sum(-1)
    if path=='segment':
        # One length vector for every batch row. A zero-length segment must return zero.
        lengths=g.lengths.expand(len(u),-1).contiguous()
        return t.segment_reduce(values.index_select(1,g.order),'sum',lengths=lengths,axis=1)
    raise ValueError('unknown reduction')

def delta(x,g):return x.index_select(1,g.b)-x.index_select(1,g.a)
def static_logits(theta,g):
    return theta[0]+theta[1]*g.ratio
def factor(q):return 1.+.2*t.tanh(q)
def static_gain(theta,g,kind):
    if kind=='native':return g.geom
    q=static_logits(theta,g)
    if kind=='static':return g.geom*factor(q)
    if kind=='dynamic':return q
    raise ValueError(kind)
def flux(x,theta,g,kind,partial,stale=None):
    jump=delta(x,g)
    if stale is not None:coef=stale
    elif kind=='dynamic':coef=g.geom*factor(partial+theta[2]*(4*jump.square()))
    else:coef=partial
    return jump*coef
def one(x,theta,g,kind,path,partial=None,stale=None):
    base=static_gain(theta,g,kind)if partial is None else partial
    u=flux(x,theta,g,kind,base,stale)
    return x+g.inv*reduce_net(u,g,path)
def roll(x,theta,g,kind,path,steps,cache=True,freeze=False):
    base=static_gain(theta,g,kind) if cache else None
    old=None
    if freeze:
        if kind!='dynamic':raise ValueError('requires changing features')
        old=g.geom*factor(static_logits(theta,g)+theta[2]*4*delta(x,g).square())
    out=[]
    for _ in range(steps):
        x=one(x,theta,g,kind,path,base,old);out.append(x)
    return t.stack(out)
def summary(x,initial,truth,g):
    a=DT/g.inv
    v=(x-truth).abs()
    return dict(maxima=v.amax((1,2)).tolist(),max_error=v.max().item(),
        final_rms=float((a*v[-1].square()).sum(1).sqrt().max()),
        drift=float(((x-initial)*a).sum(2).abs().max()),last=digest(x[-1]))
