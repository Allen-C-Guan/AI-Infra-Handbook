"""Work through the contracting index, a holed mask and a storage allocation."""
from rows import *

def sensor():
    a=t.tensor([[1,2,3],[4,5,6],[7,8,9]])
    b=t.tensor([[2,4,1],[3,1,5],[6,2,7]])
    out=a@b.T;inc=a.T@b
    assert t.equal(out,t.einsum('ik,jk->ij',a,b))
    assert t.equal(inc,t.einsum('ki,kj->ij',a,b))
    order=t.tensor([1,2,0])
    change=lambda u:u[order][:,order]
    assert t.equal(change(out),change(a)@change(b).T)
    triangular=lambda x,y:(x@y.T).tril()
    bad=int((change(triangular(a,b))-triangular(change(a),change(b))).abs().max())
    return dict(a=a.tolist(),b=b.tolist(),out=out.tolist(),inc=inc.tolist(),order=order.tolist(),bad=bad)

def tiny():
    g=t.tensor([[1,1,0,0],[1,0,1,0],[0,0,0,0]],dtype=t.bool)[:,None,None,:]
    return Example(t.zeros(3,1,1,1,dtype=t.float64),t.zeros(3,1,4,1,dtype=t.float64),
        t.tensor([2.,6.,14.,-5.],dtype=t.float64).view(1,1,4,1).repeat(3,1,1,1),
        t.zeros(1,1,1,4,dtype=t.float64),g,t.ones(3,1,1,1,dtype=t.float64))
def prefixes(keep):
    return t.arange(keep.size(-1),device=keep.device)<keep.sum(-1,keepdim=True)
def by_column(a):
    bias=a.b.detach().requires_grad_()
    table=combine_bias(bias,a.keep)
    y=F.scaled_dot_product_attention(a.q,a.k,a.v,attn_mask=table)
    g,b=t.autograd.grad(y,(table,bias),a.upstream)
    z=run(scalar_reference,a)
    check((y,b),(z[0],z[-1]),1e-12)
    p=table.softmax(-1)
    return dict(out=y.flatten().tolist(),local=g.reshape(3,-1).tolist(),total=b.flatten().tolist(),
        nan=t.isnan(p).all(-1).flatten().tolist(),finite=table.masked_fill(~a.keep,-1e4).softmax(-1).flatten(1).tolist())

def shuffle(a):
    # Move valid keys to the left independently. Keep query order fixed.
    ids=t.argsort(a.keep[:,0,0].int(),descending=True,stable=True)
    def permute(x,axis):
        u=ids[:,None,:,None] if axis==2 else ids[:,None,None,:]
        return x.gather(axis,u.expand_as(x))
    kp,vp=[permute(x,2)for x in (a.k,a.v)]
    def test(reindex):
        b=a.b.detach().requires_grad_()
        offset=b.expand(a.q.size(0),-1,-1,-1)
        if reindex:offset=permute(offset,3)
        y=explicit(a.q,kp,vp,offset,prefixes(a.keep))
        db=t.autograd.grad(y,b,a.upstream)[0]
        return dict(out=y.flatten().tolist(),db=db.flatten().tolist())
    return dict(order=ids.tolist(),wrong=test(False),right=test(True))

def space(n,h):
    b=t.zeros(1,h,n,n,dtype=t.float32)
    keep=t.ones(n,1,1,n,dtype=t.bool);keep[0,0,0,-1]=False
    view=b.expand(n,h,n,n)
    with t.profiler.profile(activities=[t.profiler.ProfilerActivity.CPU],record_shapes=True,profile_memory=True)as pr:
        full=view.masked_fill(~keep,-t.inf)
    events=[[v.name,v.cpu_memory_usage,v.self_cpu_memory_usage,v.input_shapes,
        v.cpu_parent.name if v.cpu_parent else '']for v in pr.events()if v.name.startswith('aten::')]
    assert b.untyped_storage().data_ptr()==view.untyped_storage().data_ptr()!=full.untyped_storage().data_ptr()
    assert b.isfinite().all() and full[0,0,0,-1].isneginf()
    return dict(offset=stamp(b),keep=stamp(keep),view=stamp(view),full=stamp(full),events=events)

def merge(xs,vals,flags,lens):
    start=0;m=mass=total=0.;steps=[]
    for width in lens:
        sl=slice(start,start+width);start+=width
        pairs=[(x,y)for x,y,g in zip(xs[sl],vals[sl],flags[sl])if g]
        before=m
        if pairs:
            top=max(x for x,y in pairs)
            m=max(top,m)if mass else top
        ratio=math.exp(before-m)if mass else 0.
        weights=[math.exp(x-m)for x,y in pairs]
        mass=mass*ratio+sum(weights)
        total=total*ratio+sum(w*y for w,(x,y) in zip(weights,pairs))
        steps.append([m,ratio,mass,total,total/mass if mass else 0.])
    assert start==len(xs)
    return steps

def lesson():
    a=tiny()
    right=by_column(a)
    wrong=by_column(a._replace(keep=prefixes(a.keep)))
    assert right['out']==[4.,8.,0.] and right['total']==[-4.,1.,3.,0.]
    assert wrong['out']==[4.,4.,0.] and wrong['total']==[-2.,2.,0.,0.]
    count=shuffle(a)
    rebased=shuffle(a._replace(b=t.tensor([[[[0.,0.,math.log(3),0.]]]],dtype=t.float64)))
    folds={}
    for flags in ('111','011','001','000','110','101'):
        folds[flags]=[merge([0.,math.log(2),math.log(4)],[2,5,11],[v=='1'for v in flags],split)
                      for split in ([2,1],[1,2],[1,1,1])]
    return dict(sensor=sensor(),right=right,wrong=wrong,orders=count,nonuniform=rebased,folds=folds,
                space={str(n):space(n,4) for n in (24,48,96)})
if __name__=='__main__':
    serial(lambda *a:lesson())
