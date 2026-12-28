"""FSDP2 boundaries. Instrumentation is active only for the probes."""
from ledger import *
from torch.distributed.fsdp import fully_shard
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup
from contextlib import contextmanager
from functools import wraps
policies=['root','split','keep','next','ahead']
def mesh(dev,n):
    return init_device_mesh(dev.split(':')[0],(n,),mesh_dim_names=('dp',))
class Read(t.nn.Linear):
    probe=None
    def forward(self,x):
        if self.probe is not None:self.probe('use',self.label)
        return super().forward(x)
def matrices(sizes,dev='cpu'):
    model=t.nn.Sequential(*(Read(x,y,bias=False)for x,y in zip(sizes,sizes[1:])))
    for i,module in enumerate(model):
        module.label=str(i)
        with t.no_grad():
            p=module.weight
            w=t.arange(p.numel(),dtype=t.float32).reshape_as(p)/8 if sizes[0]==3 else t.eye(*p.shape)*.75
            p.copy_(w)
    return model.to(dev)
def wrap(model,devices,policy):
    if policy!='root':
        for unit in model:fully_shard(unit,mesh=devices,reshard_after_forward=policy!='keep')
    fully_shard(model,mesh=devices,reshard_after_forward=True)
    if policy in ('next','ahead'):
        depth=1 if policy=='next'else 2
        items=list(model)
        for j,m in enumerate(items):
            m.set_modules_to_forward_prefetch(items[j+1:j+1+depth])
            m.set_modules_to_backward_prefetch(items[max(j-depth,0):j][::-1])
    return model

def optimizer(model):
    return t.optim.AdamW(model.parameters(),lr=1/32,weight_decay=.01,foreach=False,fused=False)
def input_for(i):return t.tensor([[1.,2.,3.]])+i
def gold(tick,n):
    model=matrices([3,4,2]);opt=optimizer(model)
    rows=[]
    for j in range(tick):
        opt.zero_grad(set_to_none=True)
        v=[model(input_for(i)/(j+1))for i in range(n)]
        loss=sum(z.square().sum()for z in v)/n
        loss.backward();opt.step()
        rows.append(dict(outputs=[z.detach()for z in v],params=[q.detach().clone()for q in model.parameters()],
           grads=[q.grad.detach().clone()for q in model.parameters()],states=[{k:v.clone()for k,v in opt.state[p].items()}for p in model.parameters()]))
    return rows

def compare(i,n,model,opt,target):
    values=[]
    def one(v,ref):
        a=v.to_local()if hasattr(v,'to_local')else v
        a=a.detach().cpu()
        b=ref.chunk(n,0)[i] if ref.ndim else ref
        assert a.shape==b.shape
        t.testing.assert_close(a,b,rtol=3e-5,atol=2e-5)
        return dict(shape=list(a.shape),value=a.tolist(),error=float((a-b).abs().max()))
    for j,p in enumerate(model.parameters()):
        c=dict(param=one(p,target['params'][j]))
        if p.grad is not None:c['grad']=one(p.grad,target['grads'][j])
        c['state']={k:one(opt.state[p][k],v)for k,v in target['states'][j].items()}
        values.append(c)
    return values

def groups(model):
    return {k or 'root':m._get_fsdp_state()._fsdp_param_group for k,m in model.named_modules()
       if hasattr(m,'_get_fsdp_state')and m._get_fsdp_state()._fsdp_param_group is not None}
def query(model):
    f=groups(model)
    events=[]
    def record(what,label,**other):
        status={}
        for name,g in f.items():
            held=[]
            for p in g.fsdp_params:
                u=getattr(p,'_unsharded_param',None)
                held.append(int(u.untyped_storage().nbytes())if u is not None else 0)
            transfer=g._all_gather_result
            flight=0 if transfer is None else transfer.all_gather_output.untyped_storage().nbytes()
            status[name]=[g._training_state.name,g._sharded_state.name,held,int(flight)]
        events.append(dict(at=what,label=label,status=status,**other))
    return f,events,record

@contextmanager
def inspect(model):
    f,events,record=query(model)
    labels={id(g):k for k,g in f.items()}
    restore=[]
    def method(fn,key):
        @wraps(fn)
        def call(g,*args,**kwargs):
            label=labels.get(id(g))
            if label is not None:record(key+'/in',label)
            answer=fn(g,*args,**kwargs)
            if label is not None:record(key+'/out',label)
            return answer
        return call
    def op(fn,key):
        @wraps(fn)
        def call(*args,**kwargs):
            inputs=kwargs['input']if 'input'in kwargs else args[1]
            output=kwargs['output']if 'output'in kwargs else args[0]
            record(key,'comm',send=list(inputs.shape),receive=list(output.shape),
                group=dist.get_process_group_ranks(kwargs['group']),async_op=kwargs.get('async_op'))
            return fn(*args,**kwargs)
        return call
    for m in model:m.probe=record
    for cls,names,wrap0 in [(FSDPParamGroup,['unshard','wait_for_unshard','reshard','pre_backward','post_backward'],method),
                            (dist,['all_gather_into_tensor','reduce_scatter_tensor'],op)]:
        for k in names:
            old=getattr(cls,k);restore.append((cls,k,old));setattr(cls,k,wrap0(old,k))
    try:yield events,record
    finally:
        for c,k,v in restore:setattr(c,k,v)
        for m in model:m.probe=None

def one(i,n,dev,devices,policy,sync):
    model=wrap(matrices([3,4,2],dev),devices,policy);opt=optimizer(model)
    ref=gold(1,n)[0]
    log=Ledger()
    before=log.model(model,opt)
    local=[p.to_local().detach().cpu().tolist() for p in model.parameters()]
    with inspect(model)as (events,record):
        x=input_for(i).to(dev)
        record('before','run')
        z=model(x);record('after_forward','run')
        z.square().sum().backward();record('after_backward','run')
        opt.step();sync();record('after_step','run')
    t.testing.assert_close(z.detach().cpu(),ref['outputs'][i])
    checked=compare(i,n,model,opt,ref)
    return dict(before=before,local=local,events=events,output=z.detach().cpu().tolist(),
         checked=checked,after=log.model(model,opt))
def run(i,n,dev,path,seed,sync):
    devices=mesh(dev,n)
    return dict(cases={k:one(i,n,dev,devices,k,sync)for k in policies})
if __name__=='__main__':trial(run)
