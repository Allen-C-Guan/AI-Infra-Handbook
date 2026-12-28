"""Separate storage, broadcast and merge precision. No change to the saved benchmark."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from world import *
import run
def one(dev,mode,low,T):
    x=t.tensor([1.,0.,-1/T,T],dtype=low,device=dev,requires_grad=True)
    w=t.tensor([T,0.,-T,-1.],dtype=low,device=dev,requires_grad=True)
    dt=t.float32 if mode in ('storage','vector','before')else low
    b=t.zeros((1,)if mode=='vector'else (),dtype=dt,device=dev,requires_grad=True)
    records=[]
    parts=[]
    for j,(u,v) in enumerate(zip(x.split(2),w.split(2))):
        # Identity op makes each branch's returned contribution inspectable.
        local=b.clone()
        local.retain_grad()
        if mode in ('before','broadcast'):u=u.float()
        h=u+local
        if mode=='after':h=h.float()
        a=(h*v).sum()
        parts.append(a)
        records.append((local,kind((u+local).dtype),kind(h.dtype),kind(a.dtype)))
    y=sum((v.float() if mode=='merge'else v)for v in parts)
    y.backward()
    assert t.equal(x.grad,w) and t.equal(w.grad,x)
    return dict(param=kind(b.dtype),shape=list(b.shape),y=y.item(),db=b.grad.item(),
        rows=[[original,dtype,accum,kind(local.grad.dtype),local.grad.item()]for local,original,dtype,accum in records])
if __name__=='__main__':
    dev=select('--npu'in sys.argv)
    d={k:{mode:one(dev,mode,dt,T)for mode in ('low','merge','after','storage','vector','broadcast','before')}
       for k,dt,T in [('half',t.float16,2048),('bf16',t.bfloat16,256)]}
    save(sys.argv[1],dict(source=sha(Path(__file__).read_bytes()),programs=run.versions(),device=dev,data=d))
