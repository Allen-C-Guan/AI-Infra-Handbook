"""Positive and negative tests at the actual receiving backend and a dynamic trace."""
from problem import *
from torch.nn.functional import layer_norm
def two_readers(e,x,ix,w,b):
    s,d=ix[0],ix[1]
    a=t.cat((e,x[s],x[d]),1)
    return linear(a,w,b),a
def activation(e,x,ix,w,b):
    s,d=ix[0],ix[1]
    a=t.cat((e,x[s],x[d]),1)
    return linear(t.relu(a),w,b)
def normal(e,x,ix,w,b):
    s,d=ix[0],ix[1]
    a=t.cat((e,x[s],x[d]),1)
    return linear(layer_norm(a,(a.shape[1],)),w,b)
def weight_reader(e,x,ix,w,b):
    return direct(e,x,ix,w,b)+w.square().sum()
def gate(e,x,ix,w,b):
    s,d=ix[0],ix[1]
    z=t.cat((e,x[s],x[d]),1)
    return linear(z*t.sigmoid(z),w,b)
def reverse(e,x,ix,w,b):
    s,d=ix[1],ix[0]
    return linear(t.cat((e,x[s],x[d]),1),w,b)
def no_bias(e,x,ix,w,b):
    s,d=ix[0],ix[1]
    return linear(t.cat((e,x[s],x[d]),1),w)
def extra_view(e,x,ix,w,b):
    s,d=ix[0],ix[1]
    v=x[s]
    z=t.cat((e,v,x[d]),1)
    return linear(z,w,b),v
def distinct(e,x,ix,w,b):
    s,d=ix[0],ix[1]
    second=x+1
    return linear(t.cat((e,x[s],second[d]),1),w,b)
def between(e,x,ix,w,b):
    s,d=ix[0],ix[1]
    a=t.cat((e,x[s],x[d]),1)
    v=x.square().sum()
    return linear(a,w,b)+v
def per_edge(e,x,ix,w,b):
    s,d=ix[0],ix[1]
    a=t.cat((e,x[s],x[d]),1)
    w1=w[None,:,:]*(1+e[:,0,None,None])
    return t.bmm(w1,a.unsqueeze(-1)).squeeze(-1)+b
def run(folder):
    records={}
    for k,fun in [(q.__name__,q)for q in (direct,two_readers,activation,normal,gate,reverse,weight_reader,no_bias,extra_view,distinct,between,per_edge)]+[(q,direct)for q in ('disabled','dtype','low','symbolic','isolated','empty','wrong_metadata','dtypes','eager_slices')]:
        t._dynamo.reset()
        events=[]
        wrap=backend(events,k!='disabled',threshold=3 if k in ('low','symbolic')else 0)
        def missing(gm,args):
            for n in gm.graph.nodes:
                if n.op=='placeholder':n.meta.pop('example_value',None)
            return wrap(gm,args)
        f=t.compile(fun,backend=missing if k=='wrong_metadata'else wrap,fullgraph=True,dynamic=k=='symbolic')
        inputs=features(13,0 if k=='empty'else 30,4,'vacant'if k=='isolated'else 'random',h=7,a=3)
        if k=='dtype':inputs=tuple(v.double()if v.is_floating_point()else v for v in inputs)
        if k=='dtypes':
            v=list(inputs);v[2]=v[2].int();inputs=tuple(v)
        if k=='eager_slices':
            v=list(inputs);v[1]=t.stack((v[1],v[1]),-1)[:,:,1];inputs=tuple(v)
        def evaluate(fn):
            args=trainable(inputs)
            if k=='eager_slices':args=(args[0],inputs[1].requires_grad_(),*args[2:])
            out=fn(*args);out=out if isinstance(out,tuple)else (out,)
            val=sum((k+1)*v.sum()for k,v in enumerate(out))
            grads=t.autograd.grad(val,[v for v in args if v.requires_grad],allow_unused=True)
            return [*out,*[u for u in grads if u is not None]]
        errors=compare(evaluate(fun),evaluate(f))
        r,=events
        print(k,r['attempts'],max(errors),flush=True)
        records[k]=dict(record=r,errors=errors)
        assert bool(r['rewritten'])==(k in ('direct','isolated','empty','eager_slices'))
        assert r['unchanged']==(not r['rewritten'])
    # Mark only the shared E axis dynamic in two inputs. Preserve known widths.
    dyn={}
    for policy in ('always','density','off'):
        t._dynamo.reset()
        rev=[]
        f=t.compile(direct,backend=backend(rev,policy!='off',threshold=3 if policy=='density'else 0),fullgraph=True,dynamic=False)
        rows=[]
        for m,mode in [(32,'even'),(129,'hot'),(32,'vacant'),(7,'random'),(512,'even')]:
            a=trainable(features(64,m,16,mode))
            t._dynamo.mark_dynamic(a[0],0)
            t._dynamo.mark_dynamic(a[2],1)
            y=t.ones(m,16)
            before=len(rev)
            er=compare(step(f,a,y),step(direct,a,y),atol=2e-4)
            rows.append(dict(edges=m,mode=mode,new=len(rev)-before,errors=er))
        print(policy,len(rev),rev[0]['attempts'],flush=True)
        dyn[policy]=dict(calls=rows,received=rev)
    invalid={}
    for name,bad in [('past',4),('neg',-1)]:
        q=fixture()[2];q[0,1]=bad
        try:validate(q,4,4)
        except ValueError as e:invalid[name]=str(e)
        else:raise AssertionError
    # Out-of-domain counterexample. An unreferenced NaN is multiplied by zero
    # in the projected backward. Record masks instead of serializing the NaN.
    inactive=list(fixture())
    inactive[1][-1]=float('nan')
    nan={}
    for fn in (direct,project):
        y,de,dx,dw,db=step(fn,trainable(inactive),t.ones(4,1))
        nan[fn.__name__]=dict(output=y.tolist(),finite=t.isfinite(dw).tolist())
    assert nan['direct']['output']==nan['project']['output']
    assert nan['direct']['finite']!=nan['project']['finite']
    save(folder,dict(toy=toy(),static=records,dynamic=dyn,rejected=invalid,nan=nan))
if __name__=='__main__':run(sys.argv[1])
