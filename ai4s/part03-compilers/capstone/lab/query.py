"""Controlled DeepONet-like request. Two branch inputs, two weights, one scalar, two ID columns."""
from pathlib import Path
from statistics import median
import math,sys,time,hashlib,os,json,random
import numpy as np
import torch as t

def digest(buf):return hashlib.sha256(buf).hexdigest()
def save(path,d):
    with Path(path).open("x")as f:json.dump(d,f,indent=1,ensure_ascii=False,allow_nan=False)
def load(path):return json.loads(Path(path).read_text())
def brief(x):
    a=x.detach().cpu().contiguous().numpy()
    return dict(shape=list(a.shape),dtype=str(a.dtype),sha=digest(a.tobytes()),head=a.flatten()[:8].tolist())
def validate(n,q,i,j):
    if min(n,q)<1 or n*q>2**63-1:raise ValueError("domain")
    for v,limit in [(i,n),(j,q)]:
        if v.device.type!="cpu" or v.ndim!=1 or v.dtype!=t.long:raise ValueError("layout")
        if v.numel() and (int(v.min())<0 or int(v.max())>=limit):raise ValueError("range")
    if i.shape!=j.shape:raise ValueError("length")
def request(n,q,m,width=32,mode="mixed",seed=317):
    gen=t.Generator().manual_seed(seed)
    def rand(*s):return t.randn(*s,generator=gen)*.125
    state=rand(n,9),rand(q,2),rand(9,width),rand(2,width),t.tensor(.125)
    if mode=='repeat':
        if m<64 or m%64 or n*q<64:raise ValueError("64 repeated pairs")
        picks=t.randperm(n*q,generator=gen)[:64].repeat(m//64)
        flat=picks[t.randperm(m,generator=gen)]
    elif mode=='mixed':
        flat=t.randint(n*q,(m,),generator=gen)
    elif mode=='reverse':
        flat=t.randint(n*q,(m,),generator=gen).flip(0)
    else:raise ValueError("mode")
    i=flat//q;j=flat%q
    validate(n,q,i,j)
    upstream=rand(m)
    return (*state,i,j),upstream
def ready(args,train,device='cpu'):
    return tuple(v.detach().to(device).clone().requires_grad_(train and v.dtype==t.float32)for v in args)

def pairs(x,y,a,b,c,i,j):
    left=t.tanh(t.index_select(x,0,i)@a)
    right=t.tanh(t.index_select(y,0,j)@b)
    return (left*right).sum(1)+c

def rows(x,y,a,b,c,i,j):
    left=t.index_select(t.tanh(x@a),0,i)
    right=t.index_select(t.tanh(y@b),0,j)
    return (left*right).sum(1)+c

def grid(x,y,a,b,c,i,j):
    whole=t.tanh(x@a)@t.tanh(y@b).T
    k=i*y.shape[0]+j
    return t.index_select(whole.flatten(),0,k)+c

def evaluate(fn,args,g=None):
    z=fn(*args)
    return (z,) if g is None else (z,*t.autograd.grad(z,args[:5],g))

def reference(cpu,g):
    # Independent double forward on the requested rows. Accumulate at the original
    # owners with repeated-index semantics, then propagate through each encoder.
    x,y,a,b,c,i,j=[v.numpy()for v in cpu]
    x,y,a,b=[v.astype('float64')for v in (x,y,a,b)]
    w=g.numpy().astype('float64')
    def encode(v,h):return np.tanh(np.einsum('pl,lk->pk',v,h))
    l=encode(x[i],a);r=encode(y[j],b)
    value=np.einsum('pk,pk->p',l,r)+c
    u=np.zeros((len(x),a.shape[1]));v=np.zeros((len(y),b.shape[1]))
    np.add.at(u,i,w[:,None]*r*(1-l*l))
    np.add.at(v,j,w[:,None]*l*(1-r*r))
    return tuple(t.from_numpy(np.asarray(k))for k in (value,u@a.T,v@b.T,x.T@u,y.T@v,w.sum()))
def compare(outputs,ref):
    assert len(outputs)==len(ref)
    errors=[]
    for got,want in zip(outputs,ref):
        v=got.detach().cpu()
        assert v.dtype==t.float32 and t.isfinite(v).all()
        t.testing.assert_close(v.double(),want,rtol=4e-4,atol=3e-5)
        errors.append(float((v.double()-want).abs().max())if v.numel()else 0.)
    return errors
def shape_case(n,q,m,mode='mixed',seed=317):
    args,g=request(n,q,m,mode=mode,seed=seed)
    z=reference(args,g)
    return dict(n=n,q=q,m=m,distinct=t.unique(args[-2]*q+args[-1]).numel(),mode=mode,
         seed=seed,features=[brief(x)for x in (*args,g)],truth=[brief(v)for v in z]),args,g,z
def time_jobs(jobs,wait,check,seed,count=41):
    rng=random.Random(seed)
    names=list(jobs)
    def run(k):
        a=time.perf_counter_ns()
        result=jobs[k]()
        h=time.perf_counter_ns()
        wait()
        b=time.perf_counter_ns()
        check(k,result)
        del result
        return [(h-a)/1000,(b-a)/1000]
    wait();rng.shuffle(names)
    first={k:run(k)for k in names}
    series={k:[]for k in names};order=[]
    for it in range(-5,count):
        rng.shuffle(names)
        if it>=0:order.append(names.copy())
        for k in names:
            stamp=run(k)
            if it>=0:series[k].append(stamp)
    return dict(first=first,order=order,seed=seed,samples=series,median={k:median(v[1]for v in vs)for k,vs in series.items()})
def signature(gm):
    def describe(x):
        if isinstance(x,t.Tensor):return dict(dtype=str(x.dtype),shape=list(map(str,x.shape)),stride=list(map(str,x.stride())))
        return str(type(x).__name__)
    def node(n):
        val=n.meta.get('example_value',n.meta.get('val',None))
        return dict(name=n.name,kind=n.op,op=getattr(n.target,'__name__',str(n.target)),
            parents=[s.name for s in n.all_input_nodes],spec=describe(val))
    return dict(code=gm.code,nodes=[node(n)for n in gm.graph.nodes])
def bind():
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});t.set_num_threads(1)
if __name__=='__main__':
    xs,up=request(8,128,24)
    def show(g,e):print(g.code);return g
    t.compile(pairs,backend=show,fullgraph=True,dynamic=False)(*xs)
    for item in ((32,2048,32768,'repeat'),(32,2048,32768),(8,128,256)):
        cfg,x,g,r=shape_case(*item)
        for f in (pairs,rows,grid):print(item,f.__name__,compare(evaluate(f,ready(x,True),g),r))
