"""Contraction semantics, reuse permissions and two independent complex derivatives."""
from chain import *
def toy():
    x=t.tensor([[[1,2,-1],[0,1,2]],[[-1,2,1],[2,0,-1]]],dtype=t.float64)
    a=t.tensor([[1,2],[0,-1],[3,1]],dtype=t.float64)
    w=t.tensor([[2,-1],[1,4]],dtype=t.float64)
    return x,a,w
def scalar(q,b,k,o):
    x,a,w=q
    return [[(x[b,k,i]*a[i,r]*w[r,o]).item()for r in range(a.size(1))]for i in range(a.size(0))]
def tiny():
    x,a,w=q=toy()
    y,dx,da,dw=ref=reference(q)
    terms=scalar(q,0,0,1)
    assert sum(map(sum,terms))==y[0,0,1].item()
    for fn in routes.values():errors(train(fn,q),ref,1e-12)
    u=x@a
    h=y@w.t();per=x.transpose(1,2)@h;per2=u.transpose(1,2)@y
    assert t.equal(per.sum(0),da) and t.equal(per2.sum(0),dw)
    all_inputs=[x,a,w]
    for rule in [repair,reduce_flat]:
        gu,gw=rule(y,u,w,[True,True]);gx,ga=rule(gu,x,a,[True,True])
        errors((gx,ga,gw),ref[1:])
    # A third reader still consumes r.
    weights=t.tensor([[1.,1.],[1.,-1.]],dtype=x.dtype)
    actual=t.einsum('bki,ir,kr,ro->bko',x,a,weights,w)
    assert t.equal((u*weights)@w,actual)and not t.equal(y,actual)
    x2=x.clone();x2[1,1,0]+=1
    w2=w.clone();w2[0,1]+=1
    frozen=a@w
    assert t.equal(x2@frozen,all_at_once(x2,a,w))
    assert not t.equal(frozen,a@w2)
    return dict(tensors=[v.tolist()for v in all_inputs],terms=terms,Z=u.tolist(),P=frozen.tolist(),
          ref=[v.tolist()for v in ref],perA=per.tolist(),perW=per2.tolist(),
          gate=actual.tolist(),fresh=(x2@frozen).tolist(),new_weight=(x@(a@w2)).tolist(),
          stale=(x@frozen).tolist(),ignored_batch=(per[0]-da).abs().max().item())
def real_parts(x,a,w):
    def mm(z,q):
        r,i=z.real,z.imag;u,v=q.real,q.imag
        return t.complex(r@u-i@v,r@v+i@u)
    return mm(mm(x,a),w)
def gradients():
    q=make((2,3,3,2,4),'inter',t.complex128)
    x,a,w=q;ref=reference(q)
    rows=[]
    for j,g in enumerate(ref[1:]):
        idx=np.unravel_index(g.imag.abs().argmax().item(),g.shape)
        idx=tuple(int(v)for v in idx)
        targets=[]
        for direction in (1,1j):
            vals=[]
            for sign in (1,-1):
                p=list(q);p[j]=p[j].clone();p[j][idx]+=direction*sign*1e-5
                vals.append(loss(split_left(*p)).item())
            targets.append((vals[0]-vals[1])/2e-5)
        desired=[g[idx].real.item(),g[idx].imag.item()]
        np.testing.assert_allclose(targets,desired,rtol=1e-6,atol=1e-8)
        rows.append(dict(index=idx,derivative=desired,measured=targets))
    z=x@a;h=left(*q)
    wrong=z.flatten(0,1).t()@h.flatten(0,1)
    assert not t.allclose(wrong,ref[-1])
    return dict(samples=rows,unchecked=diff(wrong,ref[-1],None),
        checks={k:errors(train(fn,q),ref,1e-10)for k,fn in {**routes,'four':real_parts}.items()},
        gradcheck=t.autograd.gradcheck(lambda *p:loss(flat_right(*p)),leaves(q)))
def lesson():
    return dict(tiny=tiny(),complex=gradients(),cost=[dict(dims=z,cost=plan(z))for z in (small,principal,thin,tie)])
if __name__=='__main__':save(sys.argv[1],lesson())
