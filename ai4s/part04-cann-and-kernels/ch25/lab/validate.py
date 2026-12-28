"""Small exact cases, perturbations, saturation and saved values. No accelerator needed."""
from intro import *
def finite(a,fn):
    gold=run(fn,a)
    out=[]
    for i,label in enumerate(('q','k','v','b')):
        dx=gold[i+1].flatten()
        j=int(dx.abs().argmax())
        def f(delta):
            new=a[i].clone()
            new.reshape(-1)[j]+=delta
            data=a._replace(**{label:new})
            return (scalar_reference(*data[:5])*a.upstream).sum().item()
        slope=(f(1e-5)-f(-1e-5))/2e-5
        assert abs(dx[j].item()-slope)<1e-8 and abs(slope)>.0001
        out.append([j,dx[j].item(),slope])
    return out

def precision():
    # Each column gets one unit of normalized mass before division.
    out={}
    for tag,dtype in [('bf16',t.bfloat16),('fp16',t.float16),('fp32',t.float32)]:
        n=4096
        u=t.arange(n,dtype=t.float32)
        values=(u>=n//2).to(dtype)
        def reduce(width):
            den=t.zeros((),dtype=dtype)
            acc=t.zeros_like(den)
            for i in range(0,n,width):
                den=den+width
                acc=acc+values[i:i+width].sum()
            return [den.item(),acc.item(),float(acc/den)]
        a=Example(t.zeros(1,1,1,1),t.zeros(1,1,n,1),values.view(1,1,n,1),t.zeros(1,1,1,n),
            t.ones(1,1,1,n,dtype=t.bool),t.ones(1,1,1,1)).on('cpu',dtype)
        y=run(stream(37),a)
        compare=run(explicit,a.on('cpu',t.float64))
        out[tag]=dict(one=reduce(1),block=reduce(32),wide=float(y[0]),error=check(y,compare,.00001))
    return out

def bytes_per_block(r,c,d,elem=2):
    # Deliberately explicit assumptions. Single copy; no buffering or scratch space.
    return dict(q=r*d*elem,k=c*d*elem,v=c*d*elem,b=r*c*elem,valid=c,
       score=r*c*4,numerator=r*d*4,maximum=r*4,mass=r*4)
def verify():
    fn=stream(3)
    trials={}
    for i,mode in enumerate(['holes','prefix','late','empty','all','none','sharp']):
        a=contract(example(3,2,4,7,5,mode,w=3))
        ref=run(scalar_reference,a)
        methods={'explicit':explicit,'sdpa':sdpa,'unrolled':lambda *v:chunks(*v,3)}
        methods.update({f'width{n}':stream(n)for n in (1,2,3,7,8)})
        trials[mode]=dict(keep=a.keep[:,0,0].tolist(),comparisons={name:check(run(f,a),ref,1e-10)for name,f in methods.items()})
        if mode=='none':assert all(v.count_nonzero()==0 for v in ref)
    a=example(3,2,4,7,5,'empty',w=3)
    slopes=finite(a,fn)
    sub=example(2,1,2,4,2,'holes')
    assert t.autograd.gradcheck(lambda *v:stream(3)(*v,sub.keep),tuple(u.requires_grad_() for u in sub[:4]))
    denied=[]
    for k,val in [('size',a._replace(b=a.b[0])),('type',a._replace(keep=a.keep.int())),
                  ('inf',a._replace(b=a.b*t.inf)),('nan',a._replace(q=a.q*t.nan))]:
        try:contract(val)
        except ValueError as e:denied.append([k,str(e)])
        else:raise AssertionError(k)
    try:
        q=a.q.detach().requires_grad_()
        t.autograd.grad(fn(q,*a[1:5]),q,a.upstream,create_graph=True)
    except RuntimeError as e:
        assert 'first derivative' in str(e)
        denied.append(['higher',str(e)])
    else:raise AssertionError('unexpected derivative level')
    a=example(8,2,12,29,8,'empty').on('cpu',t.float32)
    methods={'explicit':explicit,'sdpa':sdpa,'unrolled':lambda *v:chunks(*v,8),'stream':stream(8)}
    snapshots={k:saved(f,a)for k,f in methods.items()}
    return dict(trials=trials,finite=slopes,denied=denied,gradcheck=True,storage=snapshots,
                precision=precision(),budget={str(n):bytes_per_block(32,n,64)for n in (32,64,128)})
if __name__=='__main__':serial(lambda *a:verify())
