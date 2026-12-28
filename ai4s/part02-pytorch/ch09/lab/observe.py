"""CPU-only evidence. Observe saved payloads and Python routes separately from the ATen trace."""
import sys,collections
import torch as t
from edges import check,inputs

def fingerprint(v):
    shape=list(v.shape)
    if v.layout==t.strided:
        return dict(shape=shape,layout='strided',stride=list(v.stride()),dtype=str(v.dtype),
                    storage=v.untyped_storage().nbytes(),offset=v.storage_offset())
    return dict(shape=shape,layout=str(v.layout),nnz=v._nnz(),dtype=str(v.dtype))

def inspect_case(q,call):
    x,i,j,w,g=inputs(q);x.requires_grad_();w.requires_grad_()
    saved=[];reads=[];events=[];phase='forward'
    def pack(v):
        k=len(saved)
        meta=fingerprint(v)
        if v.layout==t.strided:
            meta['aliases']=[n for n,u in zip(('x','i','j','w','g'),(x,i,j,w,g))
                            if v.untyped_storage().data_ptr()==u.untyped_storage().data_ptr()]
        saved.append(meta)
        return k,v.detach()
    def unpack(pair):
        k,v=pair;reads.append(k);return v
    def log(frame,event,arg):
        if event!='call':return
        code=frame.f_code;name=code.co_name
        if name not in {'propagate','collect','_collect','_lift','_index_select','_index_select_safe',
                        'message','aggregate','message_and_aggregate','update','spmm','scatter',
                        'update_all','message_passing','invoke_gspmm','invoke_gsddmm','invoke_edge_udf',
                        'invoke_udf_reduce','gspmm','gsddmm','_gspmm','_gsddmm','_reduce_grad'}:return
        path=code.co_filename
        if not any(p in path for p in ('torch_geometric','dgl/','pyroute.py','dgroute.py','propagate_')):return
        env=frame.f_locals
        row=[phase,name]
        if name in ('_gspmm','gspmm','_gsddmm','gsddmm'):
            row.extend([str(env.get('op')),str(env.get('reduce_op'))])
        events.append(row)
    old=sys.getprofile()
    try:
        sys.setprofile(log)
        with t.autograd.graph.saved_tensors_hooks(pack,unpack):
            y=call(x,w)
            node=type(y.grad_fn).__name__
            phase='backward'
            dx,dw=t.autograd.grad(y,(x,w),g)
    finally:sys.setprofile(old)
    assert check(q,y,dx,dw)
    observation=dict(result=check(q,y,dx,dw),node=node,saved=saved,reads=reads,events=events)
    return observation

def operations(q,call):
    x,i,j,w,g=inputs(q);x.requires_grad_();w.requires_grad_()
    with t.profiler.profile(activities=[t.profiler.ProfilerActivity.CPU],record_shapes=True)as p:
        with t.profiler.record_function('edge_forward'):y=call(x,w)
        with t.profiler.record_function('edge_backward'):dx,dw=t.autograd.grad(y,(x,w),g)
    check(q,y,dx,dw)
    result={}
    for ev in p.events():
        if ev.name in ('edge_forward','edge_backward'):
            result[ev.name]=[q.name for q in ev.cpu_children]
    return result
