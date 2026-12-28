"""Outer ATen schema, alias behavior, and descendants from separate, identical requests."""
import sys,json
from pathlib import Path
import torch
from torch.profiler import profile,ProfilerActivity,record_function
from torch.utils._python_dispatch import TorchDispatchMode
from request import batch,serial

class Boundary(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.trace=[]
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        self.trace.append(dict(func=str(func),schema=str(func._schema)))
        return func(*args,**(kwargs or {}))

def variants(x,i,s,b,tag):
    if tag=='out':return torch.index_add(x,0,i,s,out=b)
    if tag in ('write','write_gap'):return x.index_add_(0,i,s)
    if tag=='zero':return torch.index_add(x,0,i,s,alpha=0)
    if tag=='twice':return torch.index_add(x,0,i,s,alpha=2)
    if tag=='middle':return torch.index_add(x,1,i,s)
    return torch.index_add(x,0,i,s)

def controls(tag):
    x,i,s=batch()
    if tag=='int':i=i.int()
    if tag=='empty':i=i[:0];s=s[:0]
    if tag in ('gap','write_gap'):
        t=torch.full((8,),-1,dtype=torch.long);t[::2]=i
        i=t[::2]
    if tag=='middle':x=x.unsqueeze(0);s=s.unsqueeze(0)
    if tag=='transpose':s=s.t().contiguous().t()
    b=torch.full_like(x,-7)
    return x,i,s,b

def case(tag):
    x,i,s,b=controls(tag)
    alias=x.view_as(x)
    old=x.clone()
    before=[q._version for q in (x,b,alias)]
    want=serial(x.reshape(5,2),i,s.reshape(len(i),2),{'twice':2,'zero':0}.get(tag,1)).reshape_as(x)
    with Boundary()as mode:y=variants(x,i,s,b,tag)
    write=tag in ('write','write_gap')
    assert torch.equal(y,want)
    assert torch.equal(alias,want if write else old)
    assert (y is x)==write and (y is b)==(tag=='out')
    version=[q._version for q in (x,b,alias)]
    assert len(mode.trace)==1
    args=controls(tag)
    with profile(activities=[ProfilerActivity.CPU],record_shapes=True,profile_memory=True,
            experimental_config=torch._C._profiler._ExperimentalConfig(capture_overload_names=True))as p:
        with record_function('request/'+tag):
            result=variants(*args,tag)
    assert torch.equal(result,want)
    events=[dict(name=e.name,overload=e.overload_name,parent=e.cpu_parent.name if e.cpu_parent else None,
                 shapes=e.input_shapes,total=e.cpu_memory_usage,own=e.self_cpu_memory_usage)
            for e in p.events()]
    return dict(entry=mode.trace[0],same_object=[y is x,y is b],same_start=[q.data_ptr()==y.data_ptr()for q in (x,b,alias)],
                shape=x.shape,idx_stride=i.stride(),source_stride=s.stride(),versions=[before,version],
                returned_version=y._version,x=x.tolist(),alias=alias.tolist(),out=b.tolist(),y=y.tolist(),events=events)
def main(out):
    torch.set_num_threads(1)
    tags='new write out gap write_gap int twice zero middle transpose empty'.split()
    runs={t:case(t)for t in tags}
    x,i,s=batch()
    wrong=x.clone()
    for j,v in zip(i,s):wrong[j]=x[j]+v
    assert not torch.equal(wrong,serial(x,i,s))
    assert torch.equal(serial(x,i,s),torch.ops.aten.index_add.default(x,0,i,s))
    info=dict(torch=torch.__version__,rev=torch.version.git_version,
            keys=str(torch._C._dispatch_keys(x)),with_grad=str(torch._C._dispatch_keys(x.requires_grad_())),
            include=str(torch._C._dispatch_tls_local_include_set()),exclude=str(torch._C._dispatch_tls_local_exclude_set()),
            runs=runs,last_only=wrong.tolist())
    with out.open('x')as f:json.dump(info,f,indent=1)
    print({k:v['versions'][1]for k,v in runs.items()})
if __name__=='__main__':main(Path(sys.argv[1]))
