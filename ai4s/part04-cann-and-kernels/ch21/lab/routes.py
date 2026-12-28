"""Separate process per package. Validate only canonical inputs on accelerators."""
from packing import *
from importlib import import_module
def backend(api):
    import ops_gnn as op
    assert op._pybind.npu_arch=='dav-3510'
    paths=[Path(op.__file__).parent/'spmm.py',Path(op.__file__).parent/'torch_sparse_spmm.py',Path(op._pybind.__file__)]
    paths.extend(paths[-1].parent.glob('libopsgnn*.so'))
    marks={p.name:sha(p.read_bytes()) for p in paths}
    if api=='adapter':
        ad=import_module('ops_gnn.torch_sparse_spmm')
        def execute(z,w,x):return ad.csr_spmm(z.ptr,z.col,w,x)
    else:
        assert api=='gnn'
        def execute(z,w,x):return op.spmm(z.ptr,z.col,x,op='mul',rhs=w[:,None],reduce='sum')
    return execute,marks
def cause(e):
    desc=str(e).splitlines()[0]
    return dict(exception=type(e).__name__,reason=desc.split(' This could be')[0][:240])
def raw_torch(q,dev,wait):
    p=plan(q.s,q.d,len(q.x));audit(p,q)
    a=values(q.w,p)
    x=q.x.to(dev);z=p.on(dev);w=a.to(dev)
    actions={}
    for kind in ('coo','csr'):
        tag='construct'
        try:
            A=matrix(z,w,kind,True);wait()
            actions[kind]={}
        except (ValueError,RuntimeError,TypeError)as e:
            actions[kind]=dict(stage=tag,**cause(e));continue
        for name,fn in dict(mm=lambda:t.mm(A,x),operator=lambda:A@x,
            sparse=lambda:t.sparse.mm(A,x),addmm=lambda:t.addmm(t.zeros_like(x),A,x)).items():
            try:
                y=fn();wait()
                check(y,(matrix(p,a).double().to_dense()@q.x.double()).to(q.x.dtype))
                actions[kind][name]=dict(success=True)
            except (ValueError,RuntimeError,TypeError)as e:actions[kind][name]=cause(e)
    return actions
def dispatch(folder,seed):
    dev,wait,m=setup(True)
    rec=dict(about=m,seed=seed,queries={},calls={})
    for k in ('_sparse_mm','_sparse_addmm','mm','addmm','addmm.out','_sparse_csr_tensor_unsafe'):
        op='aten::'+k
        r=t._C._dispatch_dump_table(op)
        rec['queries'][op]={v:dict(direct=t._C._dispatch_has_kernel_for_dispatch_key(op,v),
            rows=[line for line in r.splitlines() if line.startswith(v+':')])for v in
            ('PrivateUse1','SparsePrivateUse1','SparseCsrPrivateUse1')}
    for name,dtype in [('f32',t.float32),('f16',t.float16),('bf16',t.bfloat16)]:
        rec['calls'][name]=raw_torch(toy(dtype),dev,wait)
        print('NATIVE',name,str(rec['calls'][name])[:240],flush=True)
    save(folder/'routes.json',rec)

def typed(impl,dev,wait):
    evidence={}
    for name,dtype in [('f32',t.float32),('f16',t.float16),('bf16',t.bfloat16)]:
        host=toy(dtype);p=plan(host.s,host.d,len(host.x))
        audit(p,host);z=p.on(dev)
        q=host.on(dev);expected=gold(toy())
        out=evidence[name]={}
        def fn(x,w):return product(x,w,z,impl)
        for k in ['infer','x','w','both']:
            a=q.x.detach().requires_grad_(k in ('x','both'))
            b=q.w.detach().requires_grad_(k in ('w','both'))
            stage='forward'
            try:
                y=fn(a,b);wait()
                args=[u for u in (a,b)if u.requires_grad]
                stage='back'
                grad=t.autograd.grad(y,args,q.dy) if args else ()
                wait()
                indices=[0]+([1]if a.requires_grad else[])+([2]if b.requires_grad else[])
                packet={}
                for j,data in zip(indices,(y,*grad),strict=True):
                    check(data.detach().cpu().double(),expected[j])
                    packet[['y','dx','dw'][j]]=data.detach().cpu().tolist()
                out[k]=dict(dtype=str(y.dtype),**packet)
            except (ValueError,RuntimeError,TypeError)as e:
                out[k]=dict(stage=stage,**cause(e))
        print('TYPE',name,[(k,v.get('reason','ok')) for k,v in out.items()],flush=True)
    return evidence

def probe(root,seed,api):
    dev,wait,m=setup(True);mm,marks=backend(api)
    host=toy()
    z=plan(host.s,host.d,5);audit(z,host)
    a=values(host.w,z)
    q=toy(t.float32).on(dev)
    z=z.on(dev);a=a.float().to(dev)
    augmented_x=t.cat((q.x,q.x.new_ones(5,1)),1)
    gx=augmented_x.detach().requires_grad_();ga=a.detach().requires_grad_()
    def no_grad():
        # Both inputs were constructed before entering no_grad.
        with t.no_grad():return mm(z,ga,gx)
    def both():
        y=mm(z,ga,gx)
        return (y,*t.autograd.grad(y,(ga,gx),t.ones_like(y)))
    stage=dict(infer=lambda:mm(z,a,augmented_x),flag_x=lambda:mm(z,a,gx),
               flag_a=lambda:mm(z,ga,augmented_x),no_grad=no_grad,detach=lambda:mm(z,ga.detach(),gx.detach()),
               both=both)
    def all_work():return run(lambda x,w:product(x,w,z,api),q)
    stage['all']=all_work
    jobs={};status={}
    for name,fn in stage.items():
        try:
            v=fn();wait()
            if name=='all':check(v,gold(toy(t.float32)))
            else:
                u=v[0]if name=='both'else v
                check(u,t.tensor([[0,0,0],[3,5,3],[-3,5,2],[0,0,0],[0,0,0]],dtype=t.float32))
            status[name]=dict(gradfn=type((v[0]if isinstance(v,tuple)else v).grad_fn).__name__)
            jobs[name]=fn
        except (RuntimeError,ValueError,TypeError)as e:status[name]=cause(e)
    r=dict(about=m,api=api,files=marks,seed=seed,call=status,types=typed(api,dev,wait))
    r['trace']=profile(jobs,root/'raw',4,seed)
    for w in r['trace']['windows'][:len(jobs)]:print('TRACE',w['case'],[u['Type']for u in w['tasks']],flush=True)
    save(root/'routes.json',r)

if __name__=='__main__':
    root=Path(sys.argv[1]).resolve();root.mkdir()
    seed=int(sys.argv[2]);name=sys.argv[3]
    if name=='native':dispatch(root,seed)
    else:probe(root,seed,name)
