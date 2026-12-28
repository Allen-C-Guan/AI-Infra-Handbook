"""Compare CPU tensor storage deltas in the *same* PyTorch 2.10 runtime.
All cases start with a ready coordinate pattern (construction of a tensor object is included).
"""
from pathlib import Path
import torch as t,json,gc,sys,itertools
from torch.utils._python_dispatch import TorchDispatchMode
from torch.profiler import profile,ProfilerActivity,record_function
from pyroute import Weighted
from edges import direct
from sampled import RowProduct

class Products(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.logs=[];self.phase='f'
    def __torch_dispatch__(self,op,types,args=(),kwargs=None):
        v=op(*args,**(kwargs or {}))
        if t.is_tensor(v):
            node=t._C._current_autograd_node()
            self.logs.append([self.phase,str(op),node.name()if node else None,str(v.layout),list(v.shape)])
        return v

def pattern(n,k=8,c=16):
    assert n>=k
    dst=t.arange(n).repeat_interleave(k)
    # Distinct, sorted senders in each row. No implicit parallel-edge handling.
    src=((t.arange(n)[:,None]+t.arange(k))%n).sort(1).values.flatten()
    ptr=t.arange(0,n*k+1,k)
    x=(t.arange(n*c).view(n,c)%7-3).float()
    w=(t.arange(n*k)%5-2).float()
    g=(t.arange(n*c).view(n,c)%11-5).float()
    return x,src,dst,w,g,ptr
def trial(n,method,train):
    x,i,j,w,g,ptr=pattern(n)
    q=t.stack([j,i]);edge=t.stack([i,j])
    x.requires_grad_();w.requires_grad_(train)
    def call():
        if method=='pattern':return RowProduct.apply(x,w,ptr,i)
        if method=='native':return direct(x,i,j,w,n)
        if method=='list':return net(x,edge,w,(n,n))
        if method.endswith('csr'):
            a=t.sparse_csr_tensor(ptr,i,w,size=(n,n))
        else:a=t.sparse_coo_tensor(q,w,(n,n),is_coalesced=True)
        if method=='via':a=a.to_sparse_csr()
        if method.startswith('pyg'):return net(x,a,None,(n,n))
        return t.sparse.mm(a,x)
    net=Weighted()
    args=(x,w)if train else (x,)
    with t.no_grad():
        gold=direct(x,i,j,w,n)
        dx=direct(g,j,i,w,n)
        dw=(g[j]*x[i]).sum(1)
    def validate(y,grads):
        assert t.equal(y,gold) and t.equal(grads[0],dx)
        if train:assert t.equal(grads[1],dw)
    # Uninstrumented numerical control and independent observation passes.
    y=call();grads=t.autograd.grad(y,args,g)
    validate(y,grads)
    del y,grads
    with Products()as probe:
        y=call();probe.phase='b'
        grads=t.autograd.grad(y,args,g)
    validate(y,grads)
    del y,grads
    gc.collect()
    with profile(activities=[ProfilerActivity.CPU],profile_memory=True,record_shapes=False)as p:
        with record_function('trial/forward'):y=call()
        with record_function('trial/reverse'):grads=t.autograd.grad(y,args,g)
        with record_function('trial/drop_y'):del y
        with record_function('trial/drop_grads'):del grads
    events=p.profiler.kineto_results.events()
    cut=next(v.start_ns() for v in events if v.name()=='trial/reverse')
    seq=sorted([(v.start_ns(),v.nbytes())for v in events if v.name()=='[memory]'and v.nbytes()],key=lambda r:r[0])
    live=hi=hf=0;ds=[];b0=0
    for when,value in seq:
        live+=value;ds.append(value)
        if when<cut:hf=max(hf,live);b0=len(ds)
        hi=max(hi,live)
    tail=[next(v.start_ns()for v in events if v.name()=='trial/'+tag)for tag in ('drop_y','drop_grads')]
    stops=[sum(when<ts for when,v in seq)for ts in tail]
    retained=[sum(ds[:stop])for stop in stops]
    assert live==0,(live,retained)
    assert min(itertools.accumulate(ds))>=0
    return dict(n=n,method=method,grad_w=train,peak=hi,front=hf,net=retained,deltas=ds,split=b0,stops=stops,ops=probe.logs)

def main(out):
    t.set_num_threads(1)
    data=[]
    for n in (256,1024):
        for method in ('native','list','coo','csr','via','pyg_coo','pyg_csr','pattern'):
            for train in (False,True):
                v=trial(n,method,train)
                print(n,method,train,v['front'],v['peak'],v['net'],
                      [row[1]for row in v['ops']if row[-1]==[n,n] and row[-2]=='torch.strided'],flush=True)
                data.append(v)
    with out.open('x')as f:json.dump(dict(torch=t.__version__,records=data),f,indent=1)
if __name__=='__main__':main(Path(sys.argv[1]))
