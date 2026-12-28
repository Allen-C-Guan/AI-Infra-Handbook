"""A real-factor specialization of CP spectral mixing, including transforms and all gradients."""
from chain import *
def frame(n,m,c,r,b=8,seed=52):
    rnd=t.Generator().manual_seed(seed)
    def data(*shape):return t.randn(*shape,generator=rnd)*.14
    return data(b,c,n),data(c,r),data(m,r),data(r,c),data(c,c),data(b,c,n)
def transform(x,m):
    return t.view_as_real(t.fft.rfft(x,norm='ortho')[:,:,:m]).permute(0,2,1,3)
def dense(a,g,w):return (a.unsqueeze(0)*g.unsqueeze(1))@w
def contract(f,a,g,w,mode,pre=None):
    b,k,i,_=f.shape
    if mode=='factor':
        def part(y):
            return ((y@a)*g)@w
    if mode=='dense':
        p=dense(a,g,w) if pre is None else pre
        def part(y):return t.bmm(y.transpose(0,1),p).transpose(0,1)
    if mode=='sum':
        def part(y):return t.einsum('bki,ir,kr,ro->bko',y,a,g,w)
    if mode=='drop':
        def part(y):return flat_right(y,a,w)
    if mode=='fold':
        both=f.permute(3,0,1,2).reshape(2*b*k,i)
        h=(both@a).reshape(2*b,k,-1)
        z=(h*g).reshape(2*b*k,-1)@w
        return z.reshape(2,b,k,-1).permute(1,2,3,0)
    return t.stack([part(p)for p in f.unbind(-1)],dim=-1)
def restore(z,n):
    v=z.permute(0,2,1,3).contiguous()
    return t.fft.irfft(t.view_as_complex(v),n=n,norm='ortho')
def layer(q,mode,ready=None):
    x,a,g,w,v,dy=q
    if ready is not None and (mode!='dense' or any(d.requires_grad for d in (a,g,w))):
        raise ValueError('inference-only')
    f=transform(x,len(g))
    z=contract(f,a,g,w,mode,ready)
    return restore(z,x.size(2))+v@x,z
def oracle(q):
    x,a,g,w,v,h=q
    f=t.fft.rfft(x,norm='ortho')[:,:,:len(g)]
    z=t.einsum('bik,ir,kr,ro->bok',f,*[m.to(f.dtype)for m in (a,g,w)])
    y=t.fft.irfft(z,n=x.size(2),norm='ortho')+v@x
    return y,t.view_as_real(z.transpose(1,2))
def step(fn,q):
    vals=leaves(q[:-1]);y,z=fn((*vals,q[-1]))
    return (y,z,*t.autograd.grad(y,vals,q[-1]))
def main(root,dev,wait,seed):
    cases={};trace={}
    for j,(n,m,c,r) in enumerate([(512,16,16,8),(512,128,16,64),(512,128,64,8)]):
        raw=frame(n,m,c,r);ref=step(oracle,[a.double()for a in raw])
        q=move(raw,dev)
        f=transform(q[0],m);t0=stamp(f)
        table=dense(*q[1:4])
        methods={k:lambda z,k=k:layer(z,k)for k in ('factor','dense','sum','fold')}
        trainable={k:lambda fn=fn,q=q:step(fn,q)for k,fn in methods.items()}
        fw={k:lambda fn=fn,q=q:fn(q)[0]for k,fn in methods.items()}
        fw['cached']=lambda q=q,table=table:layer(q,'dense',table)[0]
        # Extract only common computation for a fair direct comparison.
        mixes={k:lambda f=f,q=q,k=k:contract(f,*q[1:4],k)for k in methods}
        checks={k:errors(fn(),ref)for k,fn in trainable.items()}
        checks['cached']=[diff(fw['cached'](),ref[0])]
        drop=diff(layer(q,'drop')[0],ref[0],None)
        changed=list(q);changed[2]=q[2].roll(1,0)
        stale=diff(layer(changed,'dense',table)[0],layer(changed,'fold')[0],None)
        meta=dict(dims=[8,n,m,c,r],inputs=params(raw),factor_bytes=sum(z.numel()*4 for z in q[1:4]),
              table=stamp(table),feature=t0,drop=drop,stale=stale,checks=checks)
        meta['times']={name:timing(jobs,wait,seed+5*j+i,19)
                   for i,(name,jobs)in enumerate([('mix',mixes),('infer',fw),('train',trainable)])}
        if j==1:trace={**mixes,**{'layer_'+k:fn for k,fn in fw.items()}}
        cases[f'{m}_{c}_{r}']=meta
        print(n,m,c,r,meta['times']['infer']['median'],flush=True)
    return dict(cases=cases,events=profile(trace,root/'trace',3,seed)if dev!='cpu'else None)
if __name__=='__main__':serial(main)
