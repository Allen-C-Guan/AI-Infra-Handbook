"""Intentionally incomplete programs. Use only on known legal, prechecked, sorted inputs."""
import torch as t
def inferred(x,i,p):
    rows=i.max().item()+1
    return x.new_zeros((rows,x.size(1))).index_add(0,i,x)

def guarded(x,i,p):
    rows=i.max().item()+1
    if rows>p.size(0)-1:
        raise ValueError('beyond domain')
    return x.new_zeros((p.size(0)-1,x.size(1))).index_add(0,i,x)

def tensor_if(x,i,p):
    if i.max()>=p.size(0)-1:
        raise ValueError('beyond domain')
    return x.new_zeros((p.size(0)-1,x.size(1))).index_add(0,i,x)

def declared(x,i,p):
    return x.new_zeros((p.size(0)-1,x.size(1))).index_add(0,i,x)

def scalar_only(x,i,p):
    return i.max().item()+1

def checked_size(x,i,p):
    count=i.max().item()+1
    t._check(count<=p.shape[0]-1)
    return count

def compact(x,i,p):
    y=declared(x,i,p)
    rows=(p[1:]>p[:-1]).nonzero().flatten()
    return rows,y.index_select(0,rows)

def compressed_wrong(x,i,p):
    y=declared(x,i,p)
    return y.abs().sum(1).nonzero().flatten()

def body(x,i,p,q):
    return q*.5+guarded(x,i,p)

def simulate(x,i,p,q,ticks):
    for _ in range(ticks):
        q=body(x,i,p,q)
    return q

ROUTES={f.__name__:f for f in (inferred,guarded,tensor_if,declared,scalar_only,checked_size,compact)}
