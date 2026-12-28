"""Transfer exercise: a topological maximum of four does not allocate a fifth row."""
import torch as t
def padded(q,ptr):
    if q.ndim!=2 or q.size(0)!=ptr[-1] or ptr[0]!=0:raise ValueError('endpoints')
    counts=[b-a for a,b in zip(ptr,ptr[1:])]
    if any(n<0 or n>4 for n in counts):raise ValueError('degree')
    # A dedicated neutral source address outside the valid rows but inside this allocated tensor.
    v=t.cat((q,q.new_zeros(1,q.size(1))),0)
    ids=t.full((len(counts),4),len(q),device=q.device,dtype=t.long)
    for i,(a,n)in enumerate(zip(ptr,counts)):
        ids[i,:n]=t.arange(a,a+n,device=q.device)
    return v[ids].sum(1)
def small():
    x=t.arange(6*37,dtype=t.float32).reshape(6,37).requires_grad_()
    ptr=[0,0,1,5,6]
    z=padded(x,ptr)
    h=t.arange(4*37,dtype=t.float32).reshape(4,37)
    e=t.tensor([1,2,2,2,2,3])
    assert t.equal(z,t.zeros_like(h).index_add_(0,e,x))
    assert t.equal(t.autograd.grad(z,x,h)[0],h[e])
    empty=padded(x[:0],[0,0,0])
    assert not empty.any()
    try:padded(x,[0,1,6])
    except ValueError:pass
    else:raise AssertionError('excess degree')
    return z[:,0].tolist()
if __name__=='__main__':print(small())
