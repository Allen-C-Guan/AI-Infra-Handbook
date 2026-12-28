"""Two distinct questions: a change of decision and the derivative of a smooth map."""
from pathlib import Path
import json,math,sys,struct
P=Path(__file__).resolve().parents[2]/'results/advanced/L37.json'
def r32(v):return struct.unpack('f',struct.pack('f',v))[0]
def pair(x):
    if len(x)==1:return x[0]
    i=len(x)//2
    return r32(pair(x[:i])+pair(x[i:]))
def serial(x):
    v=0.
    for y in x:v=r32(v+y)
    return v
def rounding():
    a=[1.]+[2.**-24]*1024+[-1.]
    return [[serial(v),pair(v),math.fsum(v)] for v in [a,[1.,-1.]+a[1:-1],a[::-1]]]
X=[1.,0.,-2.]
Z=[2.,-1.,3.]
V=[-1.,2.,.5]
H=[10.**(-j) for j in range(16)]
def smooth(x):
    ex=[math.exp(a-max(x)) for a in x]
    p=[a/sum(ex) for a in ex]
    return p,sum(a*b for a,b in zip(p,Z))
def oracle():
    p,u=smooth(X)
    dx=[pi*(z-u) for pi,z in zip(p,Z)]
    adj=sum(a*b for a,b in zip(V,dx))
    def f(t):return smooth([a+t*b for a,b in zip(X,V)])[1]
    return dict(p=p,u=u,dx=dx,dot=adj,bad=sum(pi*z*v for pi,z,v in zip(p,Z,V)),
                diff=[(f(h)-f(-h))/(2*h) for h in H])
def run():
    import torch,torch_npu
    torch.npu.set_device(0)
    tests=[]
    for dev,dtype in [('cpu',torch.float64),('npu:0',torch.float32),('npu:0',torch.bfloat16)]:
        cast=torch.float64 if dev=='cpu' else torch.float32
        g=torch.tensor([0.5016],device=dev,dtype=cast,requires_grad=True)
        rounded=g.to(dtype).to(cast)
        loss=0.5*(rounded-0.5008).square().sum()
        loss.backward()
        base=torch.tensor([X,[1000.,1000.,999.],[-3.,4.,1.]],device=dev,dtype=dtype).t().contiguous().t()
        assert not base.is_contiguous()
        x=base.requires_grad_()
        z=torch.tensor(Z,device=dev,dtype=dtype)
        mask=torch.tensor([[1,1,1],[1,1,0],[0,0,0]],device=dev,dtype=torch.bool)
        v=torch.tensor(V,device=dev,dtype=dtype)
        def fn(x):
            any_valid=mask.any(-1,keepdim=True)
            safe=torch.where(any_valid,x.masked_fill(~mask,-torch.inf),torch.zeros_like(x))
            return torch.where(any_valid,safe.softmax(-1),torch.zeros_like(x))
        p=fn(x)
        (p*z).sum().backward()
        with torch.no_grad():
            errors=[(float((fn(x+h*v)[0]*z).sum().item())-float((fn(x-h*v)[0]*z).sum().item()))/(2*h) for h in H]
            a=torch.tensor([[0.5,0.5016]],dtype=dtype,device=dev)
            winner=int(a.argmax(-1).item())
        tests.append(dict(device=dev,dtype=str(dtype),stride=list(x.stride()),p=p.detach().cpu().double().tolist(),
            grad=x.grad.cpu().double().tolist(),score=rounded.item(),grad_score=g.grad.item(),winner=winner,diff=errors))
    return dict(device=torch.npu.get_device_name(0),cases=tests,round=rounding(),ref=oracle(),h=H)
def check(d):
    true=oracle()
    assert d['round']==rounding() and d['h']==H
    assert all(math.isclose(d['ref'][k],true[k],abs_tol=1.e-12) for k in ('dot','u','bad'))
    assert abs(true['dot']-true['diff'][5])<1e-9
    mean_v=sum(t*v for t,v in zip(true['p'],V))
    jv=[t*(v-mean_v) for t,v in zip(true['p'],V)]
    assert abs(sum(z*y for z,y in zip(Z,jv))-true['dot'])<1e-13
    print(d['round'],true)
    for i,row in enumerate(d['cases']):
        assert row['stride']==[1,3]
        p,g=row['p'],row['grad']
        assert p[1]==[.5,.5,0.] and g[1]==[.75,-.75,0.] and p[2]==g[2]==[0.]*3
        err=max(abs(a-b) for field,ref in [(g[0],true['dx']),(p[0],true['p'])] for a,b in zip(field,ref))
        assert err<[1.e-12,1.e-5,1.e-2][i]
        assert (row['score']>0.501)==(row['grad_score']>0)==(i<2)
        assert row['winner']==(0 if i==2 else 1)
        back=sum(v*y for v,y in zip(V,g[0]))
        assert abs(back-true['dot'])<[1.e-12,1.e-5,1.e-2][i]
        print('dot',back)
        print(row['dtype'],row['score'],row['grad_score'],err,g[0],row['diff'][:8])
if __name__=='__main__':
    records='--records' in sys.argv
    d=json.loads(P.read_text()) if records else run()
    check(d)
    if not records:P.write_text(json.dumps(d,indent=2)+'\n')
