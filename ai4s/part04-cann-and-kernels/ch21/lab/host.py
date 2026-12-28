"""CPU boundary isolation. The reference runs outside profiler windows."""
from alternatives import *
def variants(q,z,rev):
    x,s,d,w,h=q
    v={k:(lambda a,b,kind=k:edges(a,s,d,b,kind))for k in ('row','view','mixed')}
    v.update(csr=lambda a,b:product(a,b,z),checked=lambda a,b:checked(a,b,z),
             sampled=lambda a,b:sampled(a,b,z,rev),coo=lambda a,b:product(a,b,z,'coo'))
    return v

def task(q,z,fn,mode,frozen=False):
    x,s,d,w,h=q
    a=x.detach().requires_grad_(mode!='w')
    b=w.detach().requires_grad_(mode!='x')
    keep=tuple(u for u in (a,b) if u.requires_grad)
    def full():
        y=fn(a,b)
        return (y,*t.autograd.grad(y,keep,h))
    if mode=='infer':return lambda:fn(x,w)
    if mode=='fwd':return lambda:fn(a,b)
    if frozen:
        v=fn(a,b)
        return lambda:t.autograd.grad(v,keep,h,retain_graph=True)
    return full

def capture(fn):
    fn()
    with t.profiler.profile(activities=[t.profiler.ProfilerActivity.CPU],profile_memory=True,record_shapes=True) as p:
        fn()
    ops=list(p.events())
    result=[]
    focus=('aten::_sparse_addmm','aten::to_dense','aten::_to_dense','aten::sparse_mask',
       'aten::sparse_sampled_addmm','SparseCompressedTensorBackward0','SparseAddmmBackward0',
       'CheckedCSRBackward','StencilBackward','aten::mm')
    for i,e in enumerate(ops):
        if e.name not in focus and e.self_cpu_memory_usage<1048576:continue
        node=e.cpu_parent;chain=[]
        while node is not None:
            chain.append(node.name);node=node.cpu_parent
        result.append(dict(number=i,name=e.name,parents=chain[:10],shapes=e.input_shapes,
            allocated=e.cpu_memory_usage,own=e.self_cpu_memory_usage))
    return dict(events=len(ops),selected=result)

def boundary(n):
    q=mesh(n)
    z=plan(q.s,q.d,n);rev=transpose(z)
    fns=variants(q,z,rev)
    g=gold(q);check(manual(q,z),g)
    out={}
    for name in ['csr','checked','sampled','coo','row']:
        fn=fns[name]
        for mode in (['x','w','both']if name=='csr'else['both']):
            f=task(q,z,fn,mode)
            check(f(),g if mode=='both'else(g[0],g[1 if mode=='x'else 2]))
            out[name+'_'+mode]=capture(f)
    out['leaf']=capture(lambda:csr_leaf(q,z))
    return out

def sweep(n,seed):
    q=mesh(n);z=plan(q.s,q.d,n);rev=transpose(z)
    audit(z,q);fns=variants(q,z,rev);g=gold(q)
    record=dict(inputs=q.stamp(),gold=[info(v)for v in g],u=len(z.col),plan_bytes=z.payload_bytes(),
                transpose_bytes=sum(v.numel()*v.element_size()for v in rev),times={})
    for k,fn in fns.items():
        check(fn(q.x,q.w),g[0]);check(run(fn,q),g)
    for j,mode in enumerate(('infer','fwd','back','both','x','w')):
        jobs={}
        for k,fn in fns.items():
            if mode in ('x','w')and k not in ('csr','row','checked','sampled'):continue
            jobs[k]=task(q,z,fn,mode,mode=='back')
        result=timing(jobs,lambda:None,seed+j,n=15)
        record['times'][mode]=result
        print('CPU',n,mode,{k:round(v,2)for k,v in result['median'].items()},flush=True)
    return record
def main(folder,seed):
    root=Path(folder).resolve();root.mkdir()
    dev,wait,meta=setup(False)
    record=dict(about=meta,seed=seed,mem={},sizes={})
    for j,n in enumerate(([128,1024,4096]if seed%2 else [4096,1024,128])):
        a=record['sizes'][str(n)]=sweep(n,seed+10*j)
        save(root/(str(n)+'.json'),a)
        record['mem'][str(n)]=boundary(n)
    save(root/'host.json',record)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
