"""Re-open the trained parameters, measure the plate and the independent receiver subgraph."""
from plate import *
from router import *
from learn import check_feedback,compare
from bench import compare_order
import sys,os,importlib
from time import perf_counter_ns as now
here=Path(__file__).resolve().parent

def precision(train,device):
    g=mesh();test=analytic()[0].reshape(1,-1);reports={}
    for kind,values in train['weights'].items():
        w=t.tensor(values,dtype=t.double)
        ref=check_feedback(test,w,g,kind,'index',False)
        long=roll(test,w,g,kind,'index',32,False)
        paths={}
        for dtype in ([t.float32,t.float64,t.bfloat16]if device=='cpu'else [t.float32]):
            gx=cast(g,device,dtype)
            z=test.to(device,dtype);u=w.to(device,dtype)
            for path in ('index','slots'):
                true=check_feedback(z,u,gx,kind,path,True)
                outputs=roll(z,u,gx,kind,path,32)
                times=(outputs.cpu().double()-long).abs().amax((1,2)).tolist()
                paths[str(dtype)+'.'+path]=dict(grad8=compare(true,ref),frames=times,
                    exact=summary(outputs.cpu().double(),test,analytic()[1:].reshape_as(long),g))
        reports[kind]=paths
    return reports

def plate_board(train,device):
    g=mesh();w=t.tensor(train['weights']['dynamic'],dtype=t.double)
    x=analytic()[0].reshape(1,-1)
    x=t.cat([x,x*.75,x*.5,x*.25])
    ref=roll(x,w,g,'dynamic','index',8,False)
    z=x.to(device,t.float32);params=w.to(device,t.float32)
    target=cast(g,device,t.float32)
    def job(path,cache):
        return lambda:roll(z,params,target,'dynamic',path,8,cache)
    return compare_order({k+str(h):job(k,h)for k in ('index','slots')for h in (0,1)},
                         train['seed'],ref,2e-5,wait=t.npu.synchronize)

class Vendor(t.autograd.Function):
    @staticmethod
    def forward(ctx,x,idx,ptr,library):
        ctx.save_for_backward(idx)
        return library.segment_sum_csr(x,ptr)
    @staticmethod
    def backward(ctx,g):
        idx,=ctx.saved_tensors
        return g.index_select(0,idx),None,None,None

def imports(binary=None,library=None):
    sys.path.insert(0,str(here/'recv26'))
    import ops
    lib=None;meta={}
    if binary:
        d=Path(binary).resolve()
        meta=ops.load_bridge(d)
        meta['kernel']=digest((d/'dav-3510.so').read_bytes())
    if library:
        loc=Path(library).resolve()/'python'
        os.environ['CANN_TARGET']='950'
        sys.path.insert(0,str(loc))
        import ops_gnn as lib
        assert lib._pybind.npu_arch=='dav-3510'
        meta['vendor']=digest((loc/'ops_gnn/950/_pybind.so').read_bytes())
    return ops,lib,meta
def fixture(ops,lib,seed,dev,kind,b):
    # variant 2 has exactly the same messages as the locked ch26 trial.
    data=ops.make(kind,b,2);ans,dx=ops.reference(data)
    x,d,grad=[a.to(dev)for a in data]
    ptr=ops.boundaries(kind)
    rows=Rows(8,tuple(ops.receiver(ptr,1)),0)
    call=lambda u,offset:ops.push(u,list(offset),5,-1,False,16)
    def build():return Router(rows,dev,repeat=8,accelerator=call if lib else None)
    sync=t.npu.synchronize if dev!='cpu'else lambda:None
    sync();begin=now()
    rt=build()
    full=t.tensor([0]+[i*140+p for i in range(b)for p in ptr[1:]],dtype=t.long,device=dev)
    sync();prepare=(now()-begin)/1000
    native=lambda z:z.new_zeros((8*b,37)).index_add(0,d,z)
    def routed(z):
        y,_mode,_why=rt.run(z.reshape(b,140,37),rows)
        return y.reshape(b*8,37)
    methods=dict(index=native,route=routed)
    if dev=='cpu':
        methods['segments']=lambda z:rt.run(z.view(b,140,37),rows,'segment')[0].reshape(b*8,37)
    else:
        assert rt.choose(x.view(b,140,37),rows)[0]=='recv26'
        methods['page']=lambda z:call(z,ptr)
        methods['split']=lambda z:ops.push(z,*ops.Plan(ptr,4).split().config)
        methods['library']=lambda z:Vendor.apply(z,d,full,lib)
    def train(f):
        def use():
            z=x.detach().requires_grad_()
            y=f(z)
            return y,t.autograd.grad(y,z,grad)[0]
        return use
    def execute(f):return lambda:f(x)
    setup=dict(path=rt.choose(x.view(b,140,37),rows),plan=rt.plan_id,prep_us=prepare,
          ptr=list(ptr),source=[ops.digest(z)for z in data],expected=[ops.digest(z)for z in (ans,dx)],
          scratch=b*4*37*4,handle_bytes=full.numel()*8)
    if dev!='cpu':
        bad=x.view(b,140,37)[:,:,:36]
        result=rt.run(bad,rows,'recv26')
        assert t.equal(result[0].reshape(-1,36).cpu(),ans[:,:36])
        setup['fallback']=[*result[1:],list(result[0].shape)]
        def fail(*_):raise RuntimeError('injected device error')
        try:Router(rows,dev,8,fail).run(x.view(b,140,37),rows,'recv26')
        except RuntimeError as e:assert str(e)=='injected device error'
        else:raise AssertionError('backend error swallowed')
        setup['raised']=True
    def counted(method):
        if dev!='cpu':
            sync();orig=t.npu.memory_allocated();t.npu.reset_peak_memory_stats()
        out=train(method)()
        sync()
        peak=t.npu.max_memory_allocated()-orig if dev!='cpu'else None
        assert t.equal(out[0].cpu(),ans) and t.equal(out[1].cpu(),dx)
        return peak
    costs={k:counted(f) for k,f in methods.items()}
    forward=compare_order({k:execute(f)for k,f in methods.items()},seed,ans,0,wait=sync)
    backward=compare_order({k:train(f)for k,f in methods.items()},seed,(ans,dx),0,wait=sync)
    return dict(info=setup,peak=costs,forward=forward,training=backward)
def receiver(seed,dev,binary=None,library=None):
    ops,lib,meta=imports(binary,library)
    samples={}
    for j,(kind,b)in enumerate([('skew',1),('skew',8),('skew',512),('hot',8),('even',8)]):
        samples[kind+str(b)]=fixture(ops,lib,seed+j,dev,kind,b)
    return dict(meta=meta,samples=samples)
