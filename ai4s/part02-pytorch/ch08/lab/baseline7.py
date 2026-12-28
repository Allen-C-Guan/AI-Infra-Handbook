"""Shared workload. Observation and timing are distinct executions."""
import contextlib,math,collections,gc
import torch as t
from torch import nn
T=24/512
class Field(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(3,24),nn.Tanh(),nn.Linear(24,24),nn.Tanh(),nn.Linear(24,1))
    def forward(self,p):
        x,s=p.unbind(1)
        z=t.stack(((2*math.pi*x).cos(),(2*math.pi*x).sin(),s),1)
        return z[:,0]+s*self.net(z).squeeze(-1)
def inputs():
    # Match the order of construction in the previous edition's 160 point example.
    with t.random.fork_rng(devices=[]):
        typ=t.get_default_dtype()
        try:
            t.set_default_dtype(t.float64);t.manual_seed(1801)
            z=t.rand(160,2);model=Field()
            return model,z
        finally:t.set_default_dtype(typ)
def target(z):
    return (2*math.pi*z[:,0]).cos()*(-4*math.pi**2*T*z[:,1]).exp()
def params(m):return t.cat([p.grad.flatten() for p in m.parameters()])
def stage(m,p,mode,policy,log,profile):
    def watch(tag):
        log.phase=tag
        return t.profiler.record_function('book/'+tag) if profile else contextlib.nullcontext()
    if mode=='regression':
        with watch('forward'):r=m(p)-target(p)
        log.sample()
        return r
    with watch('forward'):
        p=p.detach().clone().requires_grad_(True)
        u=m(p)
    log.sample()
    with watch('first'):
        ux,us=t.autograd.grad(u.sum(),p,create_graph=True)[0].unbind(1)
    log.sample()
    with watch('second'):
        uxx=t.autograd.grad(ux.sum(),p,create_graph=True)[0][:,0]
    log.sample()
    with watch('residual'):
        if policy=='cut':uxx=uxx.detach()
        return us-T*uxx

def storage(x):return (str(x.device),x.untyped_storage().data_ptr())
class Ticket:
    """Hold one detached alias as the packed payload, never append tensors to the log."""
    def __init__(self,value,book):
        self.value=value.detach();self.version=value._version;self.book=book
        self.id=book.add(value)
    def unpack(self):
        if self.value._version!=self.version:raise RuntimeError('modified saved operand')
        self.book.open(self.id)
        return self.value
    def __del__(self):
        if hasattr(self,'id'):self.book.drop(self.id)
class Ledger:
    """Dense CPU tensors only. Identical allocation bases count once while live."""
    def __init__(self,m,enable):
        self.enable=enable;self.fixed={storage(p)for p in m.parameters()} if enable else set()
        self.pending={};self.alloc={};self.serial=0;self.num=0
        self.live=0;self.peak=0;self.calls=0;self.events=[];self.marks=[];self.phase='start';self.block=-1
        self.peak_objects=[];self.high_at={}
    def scope(self):
        if not self.enable:return contextlib.nullcontext()
        return t.autograd.graph.saved_tensors_hooks(lambda v:Ticket(v,self),lambda obj:obj.unpack())
    def add(self,x):
        key=storage(x);size=x.untyped_storage().nbytes()
        self.num+=1;k=self.num;param=key in self.fixed
        if key not in self.alloc:
            self.serial+=1;self.alloc[key]=[self.serial,0]
            if not param:self.live+=size
        if not param:self.calls+=1
        self.alloc[key][1]+=1
        self.pending[k]=(key,param,size)
        self.events.append(dict(kind='pack',ticket=k,storage=self.alloc[key][0],shape=list(x.shape),
            stride=list(x.stride()),offset=x.storage_offset(),dtype=str(x.dtype),device=str(x.device),parameter=param,
            logical=x.numel()*x.element_size(),storage_bytes=size,live=self.live,phase=self.phase,block=self.block))
        if self.live>self.peak:
            self.peak=self.live;self.high_at=dict(phase=self.phase,block=self.block,ordinal=len(self.events))
            self.peak_objects=[i for i,(_,p,_)in self.pending.items()if not p]
        return k
    def open(self,i):
        node=t._C._current_autograd_node() if hasattr(t._C,'_current_autograd_node') else None
        self.events.append(dict(kind='read',ticket=i,node=node.name() if node else None,phase=self.phase,block=self.block,live=self.live))
    def drop(self,i):
        key,param,size=self.pending.pop(i)
        self.alloc[key][1]-=1
        if self.alloc[key][1]==0:
            del self.alloc[key]
            if not param:self.live-=size
        self.events.append(dict(kind='drop',ticket=i,phase=self.phase,block=self.block,live=self.live))
    def sample(self):
        if self.enable:self.marks.append([self.block,self.phase,self.live,self.peak,self.calls])
    def result(self):
        gc.collect()
        assert self.live==0 and not self.pending
        return dict(peak=self.peak,peak_at=self.high_at,nonparam_requests=self.calls,
                    peak_tickets=self.peak_objects,events=self.events,marks=self.marks)
def trace_request(model,inputs,mode='residual',policy='full',chunk=37,*,observe=False,profile=False):
    """Return the objective, all parameter gradients, and optional ownership observations."""
    if mode not in ['regression','residual'] or policy not in ['full','cut','immediate','deferred','mean_of_means']:
        raise ValueError((mode,policy))
    if observe and profile:raise ValueError("keep probes separate")
    if observe and inputs.device.type!='cpu':raise ValueError("ledger is CPU only")
    if policy=='cut' and mode!='residual':raise ValueError("no coordinate path to cut")
    log=Ledger(model,observe);model.zero_grad(set_to_none=True)
    blocks=inputs.split(chunk) if policy in ('immediate','deferred','mean_of_means')else (inputs,)
    pieces=[];total=None
    with log.scope():
        for j,p in enumerate(blocks):
            log.block=j
            r=stage(model,p,mode,policy,log,profile)
            log.phase='loss'
            den=len(p)*len(blocks) if policy=='mean_of_means' else len(inputs)
            loss=r.square().sum()/den
            total=loss.detach() if total is None else total+loss.detach()
            log.sample()
            if policy=='deferred':pieces.append(loss)
            else:
                log.phase='backward'
                with t.profiler.record_function('book/backward') if profile else contextlib.nullcontext():
                    loss.backward()
                log.sample()
            del loss,r
            log.phase='released';log.sample()
        if pieces:
            log.phase='backward'
            with t.profiler.record_function('book/backward') if profile else contextlib.nullcontext():
                sum(pieces).backward()
            log.sample();pieces.clear()
            log.phase='released';log.sample()
    return total,params(model),log.result() if observe else None
