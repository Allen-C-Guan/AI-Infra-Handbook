"""Run the opening dimensions. No stopwatch claim. Determine storage and error, not physical OOM."""
from observe import *
from series import initialize_backend,heap
def execute(root,npu):
    root=root.resolve();root.mkdir()
    os.environ['TORCHINDUCTOR_CACHE_DIR']=str(root/'cache')
    wait,get,mem,machine=initialize_backend(npu)
    n,m,f=100000,600000,128
    xs=features(n,m,f)
    args=trainable(xs,'npu:0'if npu else 'cpu',False)
    z=dict(n=n,m=m,f=f,budget=800000000,resident=unique(args),machine=machine,cases={})
    for k in ['base','fx']:
        ev=[]
        fn=t.compile(direct,backend=backend(ev,k=='fx',get()),fullgraph=True,dynamic=False)
        def job():return (fn(*args),)
        dest=root/k
        from contextlib import nullcontext
        with patch(dest)if not npu else nullcontext():
            tmp=job();wait();del tmp
            out,r=mem(job)
        print(k,r['peak'],r['end'],flush=True)
        assert len(ev)==1 and ev[0]['rewritten']==int(k=='fx')
        y=out[0]
        chunks=[]
        e,x,i,w,b=xs
        for u in range(0,m,4096):
            v=slice(u,u+4096)
            expected=ref((e[v],x,i[:,v],w,b))
            err=compare((y[v],),(expected,),atol=1e-5)
            chunks.append(max(err))
        rec=z['cases'][k]=dict(graphs=ev,alloc=r,chunk_max=chunks,heap=heap(out),programs=evidence(dest,True))
        print('ok',k,len(chunks),max(chunks),flush=True)
        del out,y
    save(root/'result.json',z)
if __name__=='__main__':execute(Path(sys.argv[1]),sys.argv[2]=='npu')
