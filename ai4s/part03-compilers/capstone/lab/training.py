"""Second clock window for training only. Include equally warmed eager competitors."""
from transform import *
def run(root,npu,seed):
    root=root.resolve();root.mkdir()
    if npu:
        from ascend import initialize
        air,ext=initialize()
        wait=t.npu.synchronize
        dev='npu:0';get=air.get_npu_backend
    else:
        from torch._dynamo.backends.registry import lookup_backend
        os.environ['TORCHINDUCTOR_CACHE_DIR']=str(root/'cache')
        bind()
        get=lambda:lookup_backend('inductor')
        dev='cpu';wait=lambda:None
    cases={}
    for r,sizes in enumerate([(8,128,256),(32,2048,32768)]):
        t._dynamo.reset()
        cfg,host,g,ref=shape_case(*sizes)
        kernels={};records={}
        xs=ready(host,True,dev);up=g.to(dev)
        errs={}
        def check(k,o):
            err=max(compare(o,ref))
            errs[k]=max(errs.get(k,0),err)
        for f in [pairs,rows,grid]:
            k=f.__name__;records[k]=[]
            fn=make(records[k],k,get(),validated=True)
            kernels[k]=lambda v=fn:evaluate(v,xs,up)
            kernels['eager_'+k]=lambda v=f:evaluate(v,xs,up)
        timing=time_jobs(kernels,wait,check,seed+r)
        cases[str(sizes[-1])]=dict(inputs=cfg,timing=timing,graphs=records,errors=errs)
        print('CHECK',sizes,timing['median'],flush=True)
    save(root/'result.json',dict(npu=npu,cases=cases))
if __name__=='__main__':run(Path(sys.argv[1]),'--npu'in sys.argv,int(sys.argv[2]))
