"""The contents of a geometric edge table depend on more than its allocation."""
from dataclasses import dataclass,astuple,replace
import torch as t
from pool import Pool

@dataclass(frozen=True)
class Description:
    mesh:str='A'
    parameter:int=0
    order:int=0
    basis:int=0
    normal:int=0
    serial:int=0
    def key(self,omit=None):
        if self.mesh=='?':return None
        return tuple(v for k,v in zip(('mesh','parameter','order','basis','normal'),astuple(self))if k!=omit)
def table(d,dev='cpu'):
    m=d.mesh if d.mesh!='?'else ('A'if d.serial==0 else 'B')
    x=t.tensor([[0.,0.],[2. if m=='A'else 1.,0.],[2.,1.]],device=dev)
    order=[1,0,2]if d.order else [0,1,2]
    src=t.tensor(order,device=dev);dst=(src+1)%3
    weight=t.tensor([[1.+d.parameter,1.],[2.,-1.]],device=dev)
    basis=t.tensor([[0.,1.],[-1.,0.]]if d.basis else [[1.,0.],[0.,1.]],device=dev)
    return x,src,dst,basis,weight,float(1<<d.normal)
def encode(tensors):
    x,src,dst,basis,weight,s=tensors
    delta=x.index_select(0,dst)-x.index_select(0,src)
    return ((delta@basis)@weight)/s
def raw(y):return y.detach().cpu().tolist()
def run(ds,dev,slots,omit=None,bad=False):
    cache=Pool((slots+3)*24)
    results=[];count=0
    for d in ds:
        tensors=table(d,dev);key=d.key(omit)
        if bad:key=tuple(tensors[0].shape)
        def make():
            nonlocal count
            count+=1
            return raw(encode(tensors))
        if not slots or key is None:z=make()
        else:
            ticket=cache.fetch(0,key,24,72,make)
            z=ticket.value();ticket.release()
        results.append(z)
    return dict(builds=count,rows=results)
def neighbor():
    # One-dimensional nonperiodic points. Fixed order and support.
    initial=[0.,2.,5.]
    frames=[initial,[.25,2.,4.75],[.5,2.25,4.5],[.5,2.25,4.25],[.75,2.75,4.]]
    r=2.;margin=1.
    def pairs(x,d):return [(i,j)for i in range(3)for j in range(i+1,3)if abs(x[i]-x[j])<=d]
    ref=initial;trace=[];frozen=pairs(initial,r+margin)
    for x in frames:
        move=max(abs(b-a) for a,b in zip(ref,x))
        build=x is initial or 2*move>=margin
        if build:ref=x;stored=pairs(x,r+margin)
        values=[[i,j,abs(x[i]-x[j])]for i,j in stored if abs(x[i]-x[j])<=r]
        assert [tuple(q[:2])for q in values]==pairs(x,r)
        trace.append(dict(x=x,move=move,build=build,stored=stored,used=values))
    # When both endpoints move, the original list can become incomplete.
    sparse=[0.,3.25,7.]
    next_x=[.75,2.5,7.]
    miss=[p for p in pairs(next_x,r)if p not in pairs(sparse,r+margin)]
    return dict(steps=trace,missing=miss)

def history(dev):
    x=t.tensor([1.,2.],device=dev,requires_grad=True)
    w=t.tensor([3.,4.],device=dev,requires_grad=True)
    old=x*w
    first=t.autograd.grad(old.sum(),(x,w))
    try:t.autograd.grad(old.sum(),(x,w))
    except RuntimeError as e:
        if 'second time'not in str(e)and 'freed'not in str(e):raise
    else:raise AssertionError()
    independent=x.detach().clone().requires_grad_()
    leaf=old.detach().requires_grad_()
    broken=t.autograd.grad(leaf.sum(),(independent,w),allow_unused=True)
    assert broken==(None,None)
    again=t.autograd.grad((independent*w).sum(),(independent,w))
    return dict(old=raw(old),first=list(map(raw,first)),lost=broken,fresh=list(map(raw,again)))

def semantic(dev):
    a=Description();b=replace(a,mesh='B')
    ds=[a]*4+[b]*5+[a]*3
    tracks=dict(direct=run(ds,dev,0),one=run(ds,dev,1),two=run(ds,dev,2),shape=run(ds,dev,1,bad=True))
    assert [q['builds']for q in tracks.values()]==[12,3,2,1]
    assert tracks['direct']['rows']==tracks['one']['rows']==tracks['two']['rows']
    assert [i+1 for i,(y,z)in enumerate(zip(tracks['shape']['rows'],tracks['one']['rows']))if y!=z]==list(range(5,10))
    causes={}
    for f in ('mesh','parameter','order','basis','normal'):
        other=replace(a,**{f:('B'if f=='mesh'else 1)})
        ok=run([a,other],dev,1);wrong=run([a,other],dev,1,omit=f)
        assert ok['builds']==2 and wrong['builds']==1 and ok['rows'][1]!=wrong['rows'][1]
        causes[f]=ok['rows'][1]
    unknown=run([Description('?'),Description('?',serial=1)],dev,2)
    assert unknown['builds']==2 and unknown['rows'][0]!=unknown['rows'][1]
    items=table(a,dev);x=items[0]
    initial=raw(encode(items))
    ref=x.clone()
    address=x.data_ptr()
    x.copy_(table(b,dev)[0])
    assert address==x.data_ptr()and ref.data_ptr()!=address
    changed=raw(encode(items))
    assert changed!=initial and raw(encode((ref,*items[1:])))==initial
    return dict(tracks=tracks,changes=causes,unknown=unknown,address=[True,False,initial,changed],
                neighbors=neighbor(),autograd=history(dev))
