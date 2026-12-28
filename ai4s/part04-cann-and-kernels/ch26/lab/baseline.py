"""Separate inventory, observed execution, and two user-visible clocks."""
from ops import *
import warnings

def census():
    names=['aten::index_add_','aten::index_add','aten::index_add.out','aten::scatter_add_','aten::scatter_add',
           'aten::segment_reduce','aten::_segment_reduce_backward','recv26::reduce','recv26::pull']
    keys=['PrivateUse1','CPU','Meta','Autograd','CompositeImplicitAutograd','CompositeExplicitAutograd','CompositeExplicitAutogradNonFunctional']
    return {n:dict(direct=[k for k in keys if t._C._dispatch_has_kernel_for_dispatch_key(n,k)],
        computed=t._C._dispatch_has_computed_kernel_for_dispatch_key(n,'PrivateUse1'),
        line=[s for s in t._C._dispatch_dump_table(n).splitlines()if s.startswith('PrivateUse1:')])for n in names}
def verify(result,gold):
    if isinstance(result,t.Tensor):result=(result,)
    for v,u in zip(result,gold[:len(result)],strict=True):assert v.dtype==u.dtype and t.equal(v.detach().cpu(),u)
def matrix(name):
    p=boundaries(name)
    return t.tensor([[float(i<=e<j)for e in range(E)]for i,j in zip(p,p[1:])],dtype=t.float32)
def fill(dev,name,copies,variant=0):
    host=make(name,copies,variant)
    x,d,g=[v.to(dev)for v in host]
    length=t.tensor(PATTERNS[name],dtype=t.int64).repeat(copies)
    ptr=t.cat((t.zeros(1,dtype=t.int64),length.cumsum(0))).to(dev)
    return (x,d,g,length.to(dev),ptr,matrix(name).to(dev)),reference(host)
def native(data):
    x,d,g,lens,ptr,w=data
    n=len(g)
    return dict(index=lambda x:by_id(x,d,n),scatter=lambda x:expanded(x,d,n),
        offsets=lambda x:t.segment_reduce(x,'sum',offsets=ptr),
        lengths=lambda x:t.segment_reduce(x,'sum',lengths=lens),
        matrix=lambda x:(w@x.view(-1,E,F)).reshape(-1,F))
def wrap(p):
    args=p.config
    return lambda x:push(x,*args)
def training(fn,x,g):
    y=fn(x)
    return y,t.autograd.grad(y,x,g)[0]
def jobs(ops,data):
    x,_,g=data[:3]
    q=x.detach().requires_grad_()
    return dict(front={k:lambda f=f:f(x)for k,f in ops.items()},
                train={k:lambda f=f:training(f,q,g)for k,f in ops.items()})
def timed_jobs(pool,expected,wait,seed,n=31):
    times={}
    for j,(goal,funcs)in enumerate(pool.items()):
        for k,f in funcs.items():
            y,cold=timed(f,wait)
            verify(y,expected)
            del y
        times[goal]=timing(funcs,wait,seed+j,n,validate=lambda k,y:verify_shape(y,expected))
        for f in funcs.values():verify(f(),expected)
    return times
def verify_shape(out,expected):
    if isinstance(out,t.Tensor):out=(out,)
    assert [x.shape for x in out]==[x.shape for x in expected[:len(out)]]

def main(root,dev,wait,seed):
    metadata={}
    if dev!='cpu':
        metadata=load_bridge(sys.argv[3])
        import torch_npu
        assert '950DT' in t.npu.get_device_name(0)
    reg=census()
    records={};trace=None
    for copies in (1,512):
        data,gold=fill(dev,'skew',copies)
        view=data[1][:,None].expand_as(data[0])
        methods=native(data)
        methods['own']=wrap(Plan(boundaries('skew'),4,5,True))
        methods['page']=wrap(Plan(boundaries('skew'),5))
        tests=jobs(methods,data)
        cold={}
        for k,f in tests['train'].items():
            with warnings.catch_warnings(record=True)as log:
                warnings.simplefilter('always')
                res,cost=timed(f,wait)
            verify(res,gold)
            cold[k]=dict(cost=cost,samples=[str(w.message)[:210] for w in log],answer=[digest(y)for y in res])
        ds=[digest(v)for v in data]
        times=timed_jobs(tests,gold,wait,seed+copies,19)
        if dev!='cpu' and copies==1:trace=profile(tests['train'],root/'trace',3,seed)
        records[copies]=dict(cold=cold,inputs=ds,view=stamp(view),times=times)
        print('native',copies,times['train']['median'],flush=True)
    return dict(library=metadata,registry=reg,records=records,events=trace)
if __name__=='__main__':serial(main)
