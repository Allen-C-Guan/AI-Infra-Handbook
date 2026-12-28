"""One scalar output improves while a shared parameter loses its gradient."""
from world import *
def grouping(dev,T,dtype,size,wide=False):
    x=t.tensor([1.,0.,-1/T,T],dtype=dtype,device=dev,requires_grad=True)
    w=t.tensor([T,0.,-T,-1.],dtype=dtype,device=dev,requires_grad=True)
    b=t.tensor(0.,dtype=t.float32 if wide else dtype,device=dev,requires_grad=True)
    parts=[]
    for u,v in zip(x.split(size),w.split(size)):
        if wide:u=u.float();v=v.float()
        y=(u+b)*v
        # Same explicit left fold inside each block. A distinct addition uses b once per block.
        a=y[0]
        for j in range(1,len(y)):a=a+y[j]
        parts.append(a)
    out=parts[0]
    for a in parts[1:]:out=out+a
    dx,dw,db=t.autograd.grad(out,(x,w,b))
    return dict(value=float(out.detach()),partial=[float(q.detach())for q in parts],x=x.tolist(),w=w.tolist(),
        dx=dx.tolist(),dw=dw.tolist(),db=db.item(),new=float((b.detach()-db/8).cpu()),type=kind(out.dtype))
def grid(dev,dtype,T):
    base=t.tensor([T-1,T,T+1,T+2,T+3,T+4],device=dev,dtype=t.float32)
    y=base.to(dtype)
    v=y[1]
    hist=[]
    for _ in range(8):
        v=v+1
        hist.append(v)
    upper=t.tensor([T,T+1,T+4],dtype=t.float32,device=dev)
    lower=t.tensor([T-1,T,T+3],dtype=t.float32,device=dev)
    h=t.stack(hist).float().tolist()
    return dict(T=T,encoded=y.float().tolist(),repeated=h,batch=float((y[1]+8).float()),
        high=(upper-lower).tolist(),round_first=(upper.to(dtype).float()-lower.to(dtype).float()).tolist(),
        diff_first=(upper-lower).to(dtype).float().tolist())
def classify(dev,dtype):
    x=t.tensor([1.,1/3,1e-5,65504,70000.,1e8],device=dev)
    y=x.to(dtype)
    return [float(x) if math.isfinite(float(x))else str(float(x))for x in y.float().cpu()]
def run(dev):
    v={}
    for k,dtype,T in [('half',t.float16,2048),('bf16',t.bfloat16,256)]:
        cases={f'{name}{n}':grouping(dev,T,dtype,n,name=='wide')for name in ('low','wide')for n in (4,2,1)}
        assert all(r['dx']==r['w']and r['dw']==r['x']for r in cases.values())
        for name in ['wide1','wide2','wide4']:assert (cases[name]['value'],cases[name]['db'])==(1,-1)
        assert cases['low4']['value']==0 and cases['low2']['value']==1
        assert cases['low4']['db']==-1 and cases['low2']['db']==0
        v[k]=dict(groups=cases,spacing={i:grid(dev,d,T)for i,d in types.items()})
    v['range']={k:classify(dev,dtype)for k,dtype in types.items()}
    return v
if __name__=='__main__':save(sys.argv[1],run(select('--npu'in sys.argv)))
