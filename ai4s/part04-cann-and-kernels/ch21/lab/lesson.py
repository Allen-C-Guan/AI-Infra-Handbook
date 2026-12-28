"""Exact toy graph, value-dependent failure cases and the distinction between two gradients."""
from alternatives import *

def toy_answers():
    q=toy()
    x,s,d,w,h=q
    z=plan(s,d,len(x));audit(z,q)
    expected=gold(q)
    rev=transpose(z)
    order,keys,g=group_ids(s,d,len(x))
    v=values(w,z)
    A=matrix(z,v,checked=True)
    out=t.sparse.mm(A,t.cat((x,x.new_ones(5,1)),1))
    paths={'row':lambda a,b:edges(a,s,d,b,'row'),'view':lambda a,b:edges(a,s,d,b),
           'coo':lambda a,b:product(a,b,z,'coo'),'csr':lambda a,b:product(a,b,z),
           'checked':lambda a,b:checked(a,b,z),'sampled':lambda a,b:sampled(a,b,z,rev)}
    for fn in paths.values():check(run(fn,q),expected)
    check(manual(q,z,2),expected)
    y,dx,da,layout=csr_leaf(q,z)
    check((y,dx,da[z.edge]),expected)
    # Coalescing loses edge identity unless the group mapping is preserved.
    answers=dict(inputs=[u.tolist()for u in q],ordered=order.tolist(),keys=keys.tolist(),groups=g.tolist(),
            table=[u.tolist()for u in z],values=v.tolist(),transpose=[u.tolist()for u in rev],av=out.tolist(),
            edge_msg=(w[:,None]*(x[s]-x[d])).tolist(),reference=[u.tolist()for u in expected],
            sparse_leaf=da.tolist(),layout=str(layout),calls=list(paths))
    # Reproduce only the rejected input with invariants enforced.
    try:t.sparse_csr_tensor(z.ptr,t.zeros_like(z.col),v,A.shape,check_invariants=True)
    except RuntimeError as e:answers['invalid']=str(e).splitlines()[0][:220]
    else:raise AssertionError('duplicate CSR')
    # Keep the shape and nnz but change a legal coordinate.
    b=z.col.clone();b[-1]=2
    alt=t.sparse_csr_tensor(z.ptr,b,v,A.shape,check_invariants=True)
    try:exact_slots(alt,z.ptr,z.col)
    except ValueError:answers['different_slots_rejected']=True
    else:raise AssertionError('wrong pattern')
    drop=w.detach().requires_grad_()
    vals=values(drop,z)
    bad=matrix(z,vals*(vals!=0))
    loss=(augmented(x,lambda u:t.sparse.mm(bad,u))*h).sum()
    answers['masked_zero']=t.autograd.grad(loss,drop)[0].tolist()
    assert answers['masked_zero'][4]==0 and expected[2][4]==-36
    answers['gradcheck']={k:bool(t.autograd.gradcheck(paths[k],(x.clone().requires_grad_(),w.clone().requires_grad_())))
                          for k in ('checked','sampled','csr')}
    return answers

def rejected():
    """An invalid, unchecked CPU example is not passed to any device or used for timing."""
    q=toy()
    x,s,d,w,h=q;w=w.requires_grad_()
    p=t.argsort(5*d+s,stable=True)
    ptr=rowptr(d[p],5)
    pairs=s[p]
    out=dict(ptr=ptr.tolist(),columns=pairs.tolist())
    try:t.sparse_csr_tensor(ptr,pairs,w[p],(5,5),check_invariants=True)
    except RuntimeError as e:out['checked']=str(e).splitlines()[0][:220]
    else:raise AssertionError('malformed CSR not rejected')
    try:
        bad=t.sparse_csr_tensor(ptr,pairs,w[p],(5,5),check_invariants=False)
        y=augmented(x,lambda u:t.sparse.mm(bad,u))
        out['forward']=y.tolist()
        out['grad']=t.autograd.grad(y,w,h)[0].tolist()
    except RuntimeError as e:out['unchecked']=str(e).splitlines()[0][:220]
    return out

def nonlinear():
    q=toy();x,s,d,w,h=q
    z=plan(s,d,len(x))
    by_edge=t.zeros_like(x).index_add_(0,d,(w[:,None]*(x[s]-x[d])).square())
    def square(a):
        A=matrix(z,a)
        b=t.sparse.mm(A,t.cat((x*x,x,x.new_ones(len(x),1)),1))
        return b[:,:2]-2*x*b[:,2:4]+x*x*b[:,4:]
    right=square(values(w*w,z));wrong=square(values(w,z)**2)
    check(right,by_edge);assert not t.equal(wrong,right)
    return dict(wrong=wrong.tolist(),right=right.tolist())

def rounding():
    src=t.tensor(2.**23+1,dtype=t.float32);dst=t.tensor(2.**23,dtype=t.float32)
    direct=3*(src-dst);split=3*src-3*dst
    assert direct==3 and split==4
    return [src.item(),dst.item(),direct.item(),split.item()]

def lifetime():
    q=toy();x,s,d,w,h=q;n=len(x)
    z=plan(s,d,n)
    hold=fixed(w,z,'csr')
    x2=x+1
    check(hold(x2),gold(q._replace(x=x2))[0])
    w2=w.clone();w2[4]+=1
    ref=gold(q._replace(w=w2))[0]
    check(product(x,w2,z),ref)
    assert not t.equal(hold(x),ref)
    a=values(w2,z);degree=t.zeros_like(w).new_zeros(n).index_add_(0,z.row,values(w,z))
    wrong=t.sparse.mm(matrix(z,a),x)-x*degree[:,None]
    fresh=product(x,w2,z);assert not t.equal(wrong,fresh)
    # Same coordinates but a different original order.
    order=t.tensor([1,0,2,3,4,5,6])
    switched=Problem(x,s[order],d[order],w2[order],h)
    new=plan(switched.s,switched.d,n)
    assert t.equal(new.ptr,z.ptr)and t.equal(new.col,z.col)
    try:audit(z,switched)
    except ValueError:pass
    else:raise AssertionError('old edge map silently reused')
    check(product(x,switched.w,new),ref)
    stale_map=product(x,switched.w,z)
    assert not t.equal(stale_map,ref)
    v=w.clone().requires_grad_()
    prior=values(v,z)
    def once():return t.autograd.grad((t.sparse.mm(matrix(z,prior),x)*h).sum(),v)
    once()
    try:once()
    except RuntimeError as e:reason=str(e).splitlines()[0][:170]
    else:raise AssertionError('expected old autograd graph to be released')
    return dict(old=hold(x).tolist(),wrong_degree=wrong.tolist(),stale_map=stale_map.tolist(),
                fresh=fresh.tolist(),reused_graph=reason)

def main():
    return dict(toy=toy_answers(),duplicate=rejected(),nonlinear=nonlinear(),rounding=rounding(),lifetime=lifetime())
if __name__=='__main__':setup(False);save(sys.argv[1],main())
