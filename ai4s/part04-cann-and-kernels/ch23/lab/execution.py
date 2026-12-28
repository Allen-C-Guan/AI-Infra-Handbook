"""One expression, actual planning decisions, saved storages and downstream layout."""
from chain import *
from unittest.mock import patch
left_path=[0,1,0,1]
right_path=[1,2,0,1]
def forced_left(x,a,w):return t.ops.aten.einsum(expr,[x,a,w],path=left_path)
def forced_right(x,a,w):return t.ops.aten.einsum(expr,[x,a,w],path=right_path)
def aligned(x):
    z=x.permute(0,1,2)
    flat=z.reshape(-1,x.size(2))
    return dict(source=stamp(x),flat=stamp(flat),same=x.untyped_storage().data_ptr()==flat.untyped_storage().data_ptr())
def storage_trace(fn,q):
    args=leaves(q)
    labels={v.untyped_storage().data_ptr():name for v,name in zip(args,'XAW')}
    rows=[]
    def pack(v):
        addr=v.untyped_storage().data_ptr()
        if addr not in labels:labels[addr]='T'+str(len(labels)-3)
        rows.append(dict(**stamp(v),source=labels[addr]))
        return v
    with t.autograd.graph.saved_tensors_hooks(pack,lambda z:z):
        y=fn(*args)
    grad=t.autograd.grad(y,args,y.detach())
    errors((y,*grad),reference(q))
    return rows
def cpu_trace(fn):
    with t.profiler.profile(activities=[t.profiler.ProfilerActivity.CPU],record_shapes=True,profile_memory=True)as pr:
        y=fn()
    def walk(v):
        names=[]
        while v.cpu_parent is not None:
            v=v.cpu_parent;names.append(v.name)
        return names
    return dict(result=stamp(y),ops=[
        dict(op=v.name[6:],shapes=v.input_shapes,parents=walk(v),delta=v.cpu_memory_usage,own=v.self_cpu_memory_usage)
        for v in pr.events()if v.name.startswith('aten::')])
def inspect(q):
    ref=reference(q);calls={**routes,'ATenL':forced_left,'ATenR':forced_right}
    x,a,w=q
    def schedule():
        logs=[]
        real=oe.contract_path
        def caught(*args,**kwargs):
            path,report=real(*args,**kwargs)
            logs.append(dict(path=path,algo=str(kwargs.get('optimize')),flops=int(report.opt_cost),
                largest=int(report.largest_intermediate),steps=[v[2]for v in report.contraction_list]))
            return path,report
        with patch.object(oe,'contract_path',caught):
            result=all_at_once(*q)
        diff(result,ref[0])
        return logs
    answer={}
    for key,fn in calls.items():
        answer[key]=cpu_trace(lambda:fn(*q))
        answer[key].update(saved=storage_trace(fn,q),error=errors(train(fn,q),ref))
    with planner.flags(enabled=True,strategy='auto'):yes=schedule()
    with planner.flags(enabled=False):
        no=schedule()
        off=cpu_trace(lambda:all_at_once(*q))
    return dict(inputs=params(q),aligned=aligned(x),planned=yes,disabled=no,off=off,routes=answer,
        count=plan(dims_of(q)))
def main(root,dev,wait,seed):
    assert dev=='cpu'
    cases={k+'_'+fmt:inspect(make(u,fmt))for k,u in zip(('tiny','main','thin','tie'),(small,principal,thin,tie))
           for fmt in ('row','inter')}
    # A private index can be reduced before the product.
    x,a,w=make(small,'row')
    y=t.stack([x,x*2],-1)
    def early():return t.einsum('bkin,ir->bkr',y,a)
    diff(early(),(3*x)@a)
    sliced=t.arange(2*4*10).reshape(2,4,10)
    views={k:aligned(u)for k,u in {'tail':sliced[:,:,:6],'middle':sliced[:,:2], 'skip':sliced[:,:,::2],
            'swap':sliced.transpose(1,2),'single':sliced.transpose(1,2)[:1]}.items()}
    return dict(cases=cases,early=cpu_trace(early),views=views,version=oe.__version__,strategy=planner.strategy)
if __name__=='__main__':serial(main)
