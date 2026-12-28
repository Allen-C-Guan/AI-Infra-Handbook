"""Count actual torch.compile backend entries on the CPU. Compare against eager values and gradients."""
from pairwise import *
def once(plan,data,mode,dynamic,backend):
    t.compiler.reset()
    graphs=[];calls=[]
    def capture(gm,inputs):
        graphs.append(dict(code=gm.code,index=len(calls),
             sizes=[list(map(str,a.shape)) if isinstance(a,t.Tensor)else str(a)for a in inputs]))
        if backend=='inductor':
            return t._inductor.compile(gm,inputs)
        return gm.forward
    fn=t.compile(core,dynamic=dynamic,backend=capture,fullgraph=True)
    for _ in range(2):
        for rank,items in enumerate(plan['plans'][mode]['ranks']):
            for q in items:
                inp=pack_group(q,data,'cpu')
                w=t.tensor(initial,requires_grad=True)
                v=fn(w,*inp)
                g,=t.autograd.grad(v,w)
                ref=core(w,*inp)
                expected,=t.autograd.grad(ref,w)
                assert t.allclose(g,expected,rtol=2e-5,atol=2e-5)and t.allclose(ref,v,rtol=2e-5,atol=2e-5)
                calls.append(dict(rank=rank,ids=q['ids'],shape=list(inp[0].shape),loss=v.item(),grad=g.item(),graphs=len(graphs)))
    assert len(graphs)>0
    assert calls[:len(calls)//2][-1]['graphs']==len(graphs)
    return dict(backend=backend,dynamic=dynamic,graphs=graphs,calls=calls)
def run(seed,inductor=False):
    import torch._inductor
    t.set_num_threads(1)
    p=task(seed);data,_,_=samples(p,seed)
    out={}
    with t._dynamo.config.patch(recompile_limit=64,accumulated_recompile_limit=256):
        for mode in policies:
            for dynamic in ([False]if inductor else [False,True]):
                name=mode+('/dynamic'if dynamic else '/static')
                q=once(p,data,mode,dynamic,'inductor'if inductor else 'fx')
                out[name]=q
                print(name,len(q['graphs']),flush=True)
    return dict(torch=t.__version__,seed=seed,cases=out)
if __name__=='__main__':save(sys.argv[2],run(int(sys.argv[1]),'--inductor'in sys.argv))
