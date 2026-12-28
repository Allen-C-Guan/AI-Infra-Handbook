"""A CPU lab. Only the actual narrow interface needs FP32."""
from ring import *
from clocks import serial

def wrong(data):
    base,a,h,x,g=data
    gold=manual(data)
    op=Route('factor',Topology(base,len(h)),x)
    A,H=op.form(a,h)
    xbad=A.T@(H.T@(A@x))
    d=delta(xbad,gold['y'])
    a=a.clone().requires_grad_()
    B,K=op.form(a,h)
    # Keep the values, sever the first use in the derivative.
    y=B.T@(K@(B.detach()@x))
    da=t.autograd.grad(y,a,g)[0]
    assert delta(y,gold['y'])==0 and delta(da,gold['read'])==0
    assert d>0 and delta(da,gold['da'])>0
    return dict(wrong_sign=xbad.flatten().tolist(),shift_gap=d,cut_da=da.tolist(),gap=delta(da,gold['da']))

def exercise(root,dev,wait,seed):
    assert dev=='cpu'
    tiny=convert(example(),'cpu',t.float64)
    base,a,h,x,g=tiny
    topo=Topology(base,len(h))
    bad=wrong(tiny)
    # Four admissible changes share exactly the same tensor dimensions.
    one=Route('one',topo,x).form(a,h)[0]
    def gap(v):
        return delta(one@v[3],manual(v)['y'])
    shifted=((1,2,0),a,h,x,g)
    drift=(base,a+t.tensor([.125,0.,0.]),h,x,g)
    perm=t.tensor([2,0,1])
    order=(tuple(base[j]for j in perm),a[perm],h,x[:,perm],g[:,perm])
    newer=(base,a,h.roll(1),x,g)
    gaps={k:gap(v)for k,v in dict(shift=shifted,drift=drift,order=order,filter=newer).items()}
    assert gaps['shift']==0 and min(gaps[k]for k in ('drift','order','filter'))>0
    assert t.equal((one@x)[:,perm],manual(order)['y'])
    nonlinear=manual(tiny,True)
    err=delta(one@x,nonlinear['y'])
    assert err>1
    tests={}
    for method in methods(topo,1):
        r=Route(method,topo,x)
        ordinary=check(family(tiny,method,'train')(),manual(tiny),True)
        af,hf,xf=(u.detach().requires_grad_()for u in (a,h,x))
        try:out=r.evaluate(xf,r.form(af,hf),True)
        except ValueError as exc:
            assert method in ('one','lag');extra=str(exc)
        else:
            assert method not in ('one','lag')
            extra=check((out,*t.autograd.grad(out,(xf,af,hf),g)),nonlinear,True)
        tests[method]=[ordinary,extra]
    # Translation no longer cancels against a fixed grid-dependent multiplier.
    def anchored(v):
        m=manual(v)
        return m['A'].T@(m['z']*t.arange(1,5).view(1,4,1))
    fixed=delta(anchored(tiny),anchored(shifted));assert fixed>0
    routes={}
    for c in (37,38):
        v=sample(8,70,1,c);shape=Topology(v[0],8);r=methods(shape,c)
        routes[str(c)]=r
        assert ('page'in r)==(c==37)
        if c==38:
            try:Route('page',shape,v[3])
            except ValueError:pass
            else:raise AssertionError('feature guard bypassed')
        for name in r:check(family(v,name,'train')(),manual(v),True)
    # Every value on the two sides is correct even if the directed edge is repeated.
    attested={}
    for frame in range(2):
        v=sample(8,70,3,frame=frame);shape=Topology(v[0],8)
        gold=manual(v)
        attested[str(frame)]={k:check(family(v,k,'train')(),gold,True)for k in methods(shape,37)}
    return dict(small=lesson(),bad=bad,gaps=gaps,nonlinear=err,fixed=fixed,one=one.tolist(),
          checks=tests,admit=routes,train=attested)
if __name__=='__main__':serial(exercise)
