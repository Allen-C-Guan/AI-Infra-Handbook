"""One library definition for CPU, FakeTensor and PrivateUse1. Host integers are copied."""
from plan import *
from functools import lru_cache
lib=t.library.Library('recv26','DEF')
lib.define('reduce(Tensor x, int[] ptr, int mode, int cut, bool rotate, int teams) -> Tensor')
lib.define('pull(Tensor dy, int[] ptr, int teams) -> Tensor')
push=t.ops.recv26.reduce.default
pull=t.ops.recv26.pull.default
def load_bridge(folder):
    if t.npu.device_count()!=1 or '950DT' not in t.npu.get_device_name(0):
        raise RuntimeError('one assigned 950DT required')
    so=Path(folder).resolve()/'bridge.so'
    t.ops.load_library(str(so))
    return dict(so=sha(so.read_bytes()),source=sha(Path(__file__).with_name('bridge.cpp').read_bytes()))

def compact(x,rows):
    t._check(x.dim()==2 and x.dtype==t.float32 and x.layout==t.strided,
             lambda:'FP32 matrix required')
    t._check(x.size(1)==F,lambda:'width')
    t._check(x.size(0)%rows==0,lambda:'rows')
    c=x.size(0)//rows
    t._check(c>=1,lambda:'empty')
    t._check(c<=LIMIT,lambda:'batch')
    t._check(x.is_contiguous() and not x.is_neg(),lambda:'compact layout')
    t._check(x.storage_offset()%8==0,lambda:'unaligned offset')
    return c

@t.library.register_fake('recv26::reduce')
def fake(x,ptr,mode,cut,rotate,teams):
    c=compact(x,E)
    Plan(ptr,mode,cut,rotate,teams)
    return x.new_empty(c*N,F)
@t.library.register_fake('recv26::pull')
def fake_pull(dy,ptr,teams):
    c=compact(dy,N);Plan(ptr,5,-1,False,teams)
    return dy.new_empty(c*E,F)

def cpu(x,ptr,mode,cut,rotate,teams):
    c=compact(x,E);p=Plan(ptr,mode,cut,rotate,teams)
    a=x.view(c,E,F)
    return t.stack([a[:,i:j].sum(1)for i,j in zip(p.ptr,p.ptr[1:])],1).reshape(c*N,F)
def cpu_pull(dy,ptr,teams):
    c=compact(dy,N);p=Plan(ptr,5,-1,False,teams)
    return dy.index_select(0,t.tensor(receiver(p.ptr,c),dtype=t.int64))
lib.impl('reduce',cpu,'CPU')
lib.impl('pull',cpu_pull,'CPU')

def tight(x):
    if not x.is_contiguous()or x.is_neg()or x.storage_offset()%8:return x.clone(memory_format=t.contiguous_format)
    return x
def save_push(ctx,inputs,output):
    _,ptr,mode,cut,rotate,teams=inputs
    ctx.ptr=tuple(ptr);ctx.teams=teams
def grad_push(ctx,grad):
    return pull(tight(grad),ctx.ptr,ctx.teams),None,None,None,None,None
def save_pull(ctx,inputs,output):
    _,ptr,teams=inputs
    ctx.ptr=tuple(ptr);ctx.teams=teams
def grad_pull(ctx,grad):
    return push(tight(grad),ctx.ptr,5,-1,False,ctx.teams),None,None
t.library.register_autograd('recv26::reduce',grad_push,setup_context=save_push)
t.library.register_autograd('recv26::pull',grad_pull,setup_context=save_pull)

def host_check(x,ptr,copies=1):
    if x.layout!=t.strided or x.ndim!=2 or x.size(1)==0:raise ValueError('matrix')
    if x.dtype not in (t.float32,t.float64):raise TypeError('floating input')
    if x.device.type not in ('cpu','npu'):raise ValueError('no verified backend')
    if type(copies)!=int or copies<=0 or x.size(0)%copies:raise ValueError('copy count')
    if isinstance(ptr,t.Tensor):
        if ptr.ndim!=1 or ptr.dtype!=t.int64:raise TypeError('rank one int64 offsets')
        ptr=ptr.detach().cpu().tolist()
    return edges(ptr,x.size(0)//copies)
def by_id(x,ids,n):
    return x.new_zeros((n,x.size(1))).index_add_(0,ids,x)
def expanded(x,ids,n):
    return x.new_zeros((n,x.size(1))).scatter_add_(0,ids[:,None].expand_as(x),x)
def generic(x,p,copies):
    if len(p)==1:return x.clone(memory_format=t.contiguous_format)
    if p[-1]==0:return x.new_zeros(((len(p)-1)*copies,x.size(1)))+x.sum(0)
    ids=t.tensor(receiver(p,copies),device=x.device,dtype=t.long)
    return by_id(x,ids,(len(p)-1)*copies)
def dispatch(x,ptr,copies=1,mode=4,split=False,rotate=False,teams=16,workspace=None):
    p=host_check(x,ptr,copies)
    if type(split)!=bool or type(rotate)!=bool:raise TypeError('switches')
    if type(mode)!=int or mode not in range(6)or type(teams)!=int or not 1<=teams<=16:
        raise ValueError('configuration')
    if workspace is not None and (type(workspace)!=int or workspace<0):raise ValueError('scratch cap')
    if mode==5 and (split or rotate):raise ValueError('packed owns all rows')
    if x.device.type=='npu' and x.dtype!=t.float32:raise ValueError('no validated device route for dtype')
    if (x.shape[1]!=F or p[-1]!=E or len(p)!=9 or copies>LIMIT or x.dtype!=t.float32
            or t.are_deterministic_algorithms_enabled()):
        return generic(x,p,copies),'native'
    candidate=Plan(p,mode,-1,rotate,teams)
    if split and (workspace is None or workspace>=4*copies*F*4):
        candidate=candidate.split()
    a=tight(x)
    y=push(a,*candidate.config)
    return y,('copy+'if a is not x else '')+PIPE[mode]+('/join'if candidate.cut>=0 else '')
