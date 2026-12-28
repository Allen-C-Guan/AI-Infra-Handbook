"""Identical state elements and contracts for eager, CPU Inductor and TorchAir."""
from reference import *
import torch as t
def direct(base,x,i):return base.index_add(0,i,x)
def zero(base,x,i):return x.new_zeros((8,37)).index_add(0,i,x)
def slots(base,x,g):
    padded=t.cat((x,x.new_zeros((1,37))),dim=0)
    v=padded.index_select(0,g).view(8,16,4,37)
    return base+v.sum(2).sum(1)
def broadcast(base,x,i):
    return base.scatter_add(0,i[:,None].expand(-1,x.shape[1]),x)
def ring(x,a):
    for _ in range(16):
        x=x+a*(t.roll(x,1,-1)-x)
    return x
def by_slices(x,a):
    for _ in range(16):
        x=x+a*(t.cat([x[:,-1:],x[:,:-1]],dim=-1)-x)
    return x
def history(x,a):
    rows=[]
    for _ in range(16):
        x=x+a*(t.roll(x,1,-1)-x)
        rows.append(x)
    return x,t.stack(rows)
def slice_history(x,a):
    rows=[]
    for _ in range(16):
        x=x+a*(t.cat([x[:,-1:],x[:,:-1]],dim=-1)-x)
        rows.append(x)
    return x,t.stack(rows)
def objective(x,a):return ring(x,a).square().sum()
def split_loss(x,a):return by_slices(x,a).square().sum()
OPS={fn.__name__:fn for fn in (direct,zero,slots,broadcast)}
PERIODIC={fn.__name__:fn for fn in (ring,by_slices,history,slice_history,objective,split_loss)}
SPARSE=['direct64','direct32','zero64','zero32','slots64','slots32','broadcast64']
NAMES=SPARSE+list(PERIODIC)
def function(name):
    if name in PERIODIC:return PERIODIC[name]
    return OPS[name[:-2]]
def setup(name,device='cpu',train=False,shuffled=False):
    if name in PERIODIC:
        record=seed()
        checked=evolve(*record)
        values=[t.from_numpy(v.copy()).to(device).requires_grad_(train) for v in record]
        return tuple(values),None,checked
    b,x,i,w=example()
    if shuffled:
        i=i[np.random.default_rng(16).permutation(len(i))]
    kind=np.int32 if name.endswith('32')else np.int64
    idx=indices(i,B,kind)
    if name.startswith('slots'):
        idx=table_plan(i,kind);verify_plan(idx,i)
    checked=sparse(b,x,i,w,name.startswith('zero'))
    args=[t.from_numpy(v).to(device)for v in [b,x,idx]]
    if train:
        args[0].requires_grad_()
        args[1].requires_grad_()
    return tuple(args),t.from_numpy(w).to(device),checked
def execute(fn,name,args,w,train):
    y=fn(*args)
    if name in SPARSE:
        if not train:return dict(y=y)
        loss=(w*y).sum()
        db,dx=t.autograd.grad(loss,args[:2],allow_unused=True)
        return dict(y=y,loss=loss,db=db,dx=dx)
    if name in ('history','slice_history'):return dict(final=y[0],history=y[1])
    if name in ('objective','split_loss'):
        if not train:return dict(loss=y)
        dx,da=t.autograd.grad(y,args)
        return dict(loss=y,dx=dx,da=da)
    return dict(final=y)
def describe(x):
    if isinstance(x,t.Tensor):
        return dict(shape=list(x.shape),dtype=str(x.dtype),stride=list(x.stride()),offset=x.storage_offset(),
                    device=str(x.device),grad=x.requires_grad,bytes=x.numel()*x.element_size())
    return canon(x)
def result(got,args,ref):
    main=got.get('y',got.get('final',got.get('loss')))
    if 'y'in got:
        assert not t._C._is_alias_of(args[0],main)
        assert t.equal(args[0].detach().cpu(),t.from_numpy(fields()[0]))
    real={k:(v.detach().cpu().numpy()if v is not None else None)for k,v in got.items()}
    return inspect(real,ref,'y'in got)
def record(g):
    nodes=[]
    for v in g.graph.nodes:
        item=v.meta.get('val',v.meta.get('example_value'))
        node=dict(name=v.name,kind=v.op,target=canon(v.target),args=canon(v.args),
                  args_kw=canon(v.kwargs),parents=[t0.name for t0 in v.all_input_nodes],
                  values=[describe(x) for x in t.utils._pytree.tree_leaves(item)])
        nodes.append(node)
    return dict(code=g.code,nodes=nodes,calls=[v['target']for v in nodes if v['kind'].startswith('call')])
def main(out):
    r={}
    for name in NAMES:
        train=name in SPARSE or name in ('objective','split_loss')
        tests=[]
        for rev in ([False,True]if name in SPARSE else [False]):
            args,w,ref=setup(name,train=train,shuffled=rev)
            fn=function(name)
            got=execute(fn,name,args,w,train)
            tests.append(dict(inputs=list(map(describe,args)),output=result(got,args,ref),shuffled=rev))
        r[name]=tests
    b,x,i=setup('direct64')[0]
    view=i[:,None].expand(-1,37)
    r['alias']=dict(view=describe(view),owner_bytes=i.untyped_storage().nbytes(),
        shared=t._C._is_alias_of(view,i),copy_bytes=view.contiguous().untyped_storage().nbytes())
    dump(out,r)
if __name__=='__main__':main(sys.argv[1])
