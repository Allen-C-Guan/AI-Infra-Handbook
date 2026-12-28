"""A small directed message layer, its named live storages, and an independent solver."""
import torch, math
from torch import nn
from contextlib import nullcontext

def features(n,d):
    rng=torch.Generator().manual_seed(202603+n*11+d)
    x=torch.rand(n,d,generator=rng)-.5
    w=(torch.rand(d,2*d,generator=rng)-.5)/d
    return x,w

def edges(n,k,order):
    if not 0<k<n:raise ValueError('degree')
    dst=torch.arange(n).repeat_interleave(k)
    src=(dst+torch.arange(1,k+1).repeat(n))%n
    ij=torch.stack((src,dst))
    if order=='random':
        ix=torch.randperm(ij.size(1),generator=torch.Generator().manual_seed(441))
        return ij[:,ix]
    if order!='sorted':raise ValueError(order)
    return ij

def tiny():
    return (torch.arange(1,13,dtype=torch.float32).view(4,3).clone(),
            torch.tensor([[0,1,1,2,2,3],[1,0,2,1,3,2]]),
            torch.cat((torch.eye(3),-torch.eye(3)),dim=1))

def active(name,tensors,ledger):
    # Record backing-store metadata only. Never retain the storage or tensor.
    sizes={}
    seen=set()
    for label,x in tensors:
        store=x.untyped_storage()
        assert store.data_ptr() not in seen
        seen.add(store.data_ptr())
        sizes[label]=store.nbytes()
    ledger.append(dict(after=name,sizes=sizes,live=sum(sizes.values())))

class Message(nn.Module):
    def forward(self,x,ij,w,mode,ledger=None,mark=False):
        d=x.shape[1]
        src,dst=ij.unbind(0)
        def zone(s):return torch.profiler.record_function('field/'+s) if mark else nullcontext()
        if ledger is not None:
            base=[('X',x),('I',ij),('W',w)]
            active('base',base,ledger)
        with zone('send'):
            a=x.index_select(0,src)
        if ledger is not None:active('gather_L',base+[('L',a)],ledger)
        if mode=='cat':
            with zone('receive'):
                b=x.index_select(0,dst)
            if ledger is not None:active('gather_R',base+[('L',a),('R',b)],ledger)
            with zone('cat'):
                c=torch.cat((a,b),dim=1)
            if ledger is not None:active('cat',base+[('L',a),('R',b),('C',c)],ledger)
            del a,b
            with zone('linear'):
                m=c@w.t()
            if ledger is not None:active('linear',base+[('C',c),('M',m)],ledger)
            del c
        elif mode=='split':
            with zone('linear_left'):
                m=a@w[:,:d].t()
            if ledger is not None:active('linear_L',base+[('L',a),('M',m)],ledger)
            del a
            with zone('receive'):
                b=x.index_select(0,dst)
            with zone('linear_right'):
                r=b@w[:,d:].t()
            if ledger is not None:active('linear_R',base+[('M',m),('R',b),('U',r)],ledger)
            del b
            with zone('add'):
                m.add_(r)
            del r
        else:raise ValueError(mode)
        with zone('scatter'):
            out=torch.zeros_like(x)
            out.index_add_(0,dst,m)
        if ledger is not None:active('sum',base+[('M',m),('Y',out)],ledger)
        del m
        if ledger is not None:active('return',base+[('Y',out)],ledger)
        return out

def capacity(n,d,k,mode):
    e=n*k
    base=4*n*d+16*e+8*d*d
    return base+max(4*e*d*(4 if mode=='cat' else 3),4*(n+e)*d)

def reference(x,w,k):
    # Dense equivalent for this regular directed ring only. No graph table or scatter.
    d=x.shape[1]
    return sum(torch.roll(x,-j,0)@w[:,:d].t() for j in range(1,k+1))+k*(x@w[:,d:].t())

def rollout(fn,x,k,steps=8):
    states=[]
    for _ in range(steps):
        x=.75*x+fn(x)/float(4*k)
        states.append(x)
    return torch.stack(states)

def trajectory(n=512,d=16,k=8):
    block=Message()
    x,w=features(n,d)
    ref=rollout(lambda x:reference(x,w.double(),k),x.double(),k)
    paths={}
    def errors(values):
        return ((ref-values.double()).abs().flatten(1).amax(1)).tolist()
    for order in ('sorted','random'):
        ij=edges(n,k,order)
        for mode in ('cat','split'):
            y=rollout(lambda x:block(x,ij,w,mode),x,k)
            e=errors(y)
            assert max(e)<=1e-6
            paths[order+'_'+mode]=e
    # A publishing shortcut only refreshes every second frame. Index 0 is physical step 1.
    stale=y.clone()
    stale[0]=x
    stale[2::2]=y[1:-1:2]
    paths['stale']=errors(stale)
    assert paths['stale'][-1]<=1e-6 and max(paths['stale'])>.01
    return paths
