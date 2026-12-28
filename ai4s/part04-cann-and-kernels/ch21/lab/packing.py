"""Plan records are immutable by contract. Values and autograd graphs never enter a plan."""
from problem import *
class Table(NamedTuple):
    ptr:t.Tensor
    col:t.Tensor
    row:t.Tensor
    edge:t.Tensor  # original edge -> unique slot
    def on(self,dev):return Table(*(v.to(dev)for v in self))
    def payload_bytes(self):return sum(z.numel()*z.element_size()for z in self)

def group_ids(s,d,n):
    key=n*d+s
    order=t.argsort(key,stable=True)
    unique,g=t.unique_consecutive(key.index_select(0,order),return_inverse=True)
    return order,unique,g
def invert(order,g):
    edge=t.empty_like(g)
    edge.scatter_(0,order,g)
    return edge
def rowptr(rows,n):
    # The count of indices strictly below r is the first position in row r.
    cuts=t.arange(n+1,dtype=rows.dtype,device=rows.device)
    return t.searchsorted(rows,cuts)
def plan(s,d,n):
    order,unique,g=group_ids(s,d,n)
    row=unique//n
    return Table(rowptr(row,n),unique%n,row,invert(order,g))

def audit(z,q):
    validate(q);n=len(q.x)
    ptr,col,row,e=z
    if any(v.dtype!=t.int64 or v.device.type!='cpu' or v.ndim!=1 for v in z):raise ValueError('metadata')
    if len(ptr)!=n+1 or ptr[0]!=0 or ptr[-1]!=len(col) or (ptr[1:]<ptr[:-1]).any():raise ValueError('rowptr')
    if not t.equal(row,t.arange(n).repeat_interleave(ptr.diff())):raise ValueError('row mismatch')
    if len(col)and(col.min()<0 or col.max()>=n):raise ValueError('column range')
    key=n*row+col
    if not (key[1:]>key[:-1]).all():raise ValueError('not canonical')
    if e.shape!=q.d.shape or (len(e)and(e.min()<0 or e.max()>=len(col))):raise ValueError('mapping')
    if not t.equal(key[e],n*q.d+q.s) or len(t.unique(e))!=len(key):raise ValueError('wrong endpoint mapping')
def transpose(z):
    n=len(z.ptr)-1
    order=t.argsort(z.col,stable=True)
    return rowptr(z.col[order],n),z.row[order],order
def values(w,z):
    return w.new_zeros(len(z.col)).index_add_(0,z.edge,w)
def matrix(z,a,layout='csr',checked=False):
    n=len(z.ptr)-1
    if layout=='csr':
        return t.sparse_csr_tensor(z.ptr,z.col,a,(n,n),check_invariants=checked)
    if layout=='coo':
        return t.sparse_coo_tensor(t.stack((z.row,z.col)),a,(n,n),is_coalesced=True,check_invariants=checked)
    raise ValueError(layout)
def augmented(x,mm):
    u=t.cat([x,x.new_ones((len(x),1))],dim=1)
    b=mm(u)
    return b[:,:-1]-x*b[:,-1:]
def product(x,w,z,impl='csr'):
    a=values(w,z)
    if impl=='gnn':
        import ops_gnn
        def mm(y):return ops_gnn.spmm(z.ptr,z.col,y,op='mul',rhs=a[:,None],reduce='sum')
    elif impl=='adapter':
        from ops_gnn import torch_sparse_spmm as ad
        def mm(y):return ad.csr_spmm(z.ptr,z.col,a,y)
    else:
        A=matrix(z,a,impl)
        def mm(y):return t.sparse.mm(A,y)
    return augmented(x,mm)
def fixed(w,z,impl):
    """Inference only. The caller owns the lifetime and verifies value identity."""
    if w.requires_grad:raise ValueError('fixed values only')
    a=values(w,z)
    if impl=='csr':
        A=matrix(z,a)
        return lambda x:augmented(x,lambda v:t.sparse.mm(A,v))
    if impl=='gnn':
        import ops_gnn
        return lambda x:augmented(x,lambda v:ops_gnn.spmm(z.ptr,z.col,v,op='mul',rhs=a[:,None],reduce='sum'))
    if impl=='adapter':
        from ops_gnn import torch_sparse_spmm as ad
        return lambda x:augmented(x,lambda v:ad.csr_spmm(z.ptr,z.col,a,v))
    raise ValueError(impl)
def manual(q,z,chunk=256):
    x,_,_,w,h=q
    a=values(w,z)
    A=matrix(z,a)
    y=augmented(x,lambda u:t.sparse.mm(A,u))
    deg=x.new_zeros(len(x)).index_add_(0,z.row,a)
    ptr,col,perm=transpose(z)
    AT=t.sparse_csr_tensor(ptr,col,a[perm],A.shape,check_invariants=True)
    dx=t.sparse.mm(AT,h)-h*deg[:,None]
    if chunk<1:raise ValueError('chunk')
    da=t.empty_like(a)
    for lo in range(0,len(a),chunk):
        sl=slice(lo,lo+chunk)
        r=z.row[sl];c=z.col[sl]
        da[sl]=((x[c]-x[r])*h[r]).sum(1)
    return y,dx,da[z.edge]
