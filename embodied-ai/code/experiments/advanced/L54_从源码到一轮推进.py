"""Start two fresh Python interpreters, share one new local cache. CPU Warp only."""
import sys,json,statistics,random,os,tempfile,subprocess,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'results/advanced/L54.json'
K=Path(__file__).with_name('motion_kernels.py')
def worker():
    before=time.perf_counter()
    import warp as wp,numpy as np
    wp.init()
    wp.set_device('cpu')
    import motion_kernels as kernel
    init=time.perf_counter()-before
    dev='cpu'
    h=.125
    def timing(fn,count=1):
        wp.synchronize_device(dev)
        t=time.perf_counter_ns()
        for _ in range(count):fn()
        wp.synchronize_device(dev)
        return (time.perf_counter_ns()-t)/count/1000
    def particle(n):
        x=wp.ones(n,dtype=float)
        v=wp.full(n,-.5,dtype=float)
        a=wp.full(n,2.,dtype=float)
        y=wp.zeros(n,dtype=float)
        def once():wp.launch(kernel.advance,n,inputs=[x,v,a,h],outputs=[y],device=dev)
        return once,(x,v,a,y)
    f,buf=particle(256)
    first=timing(f)
    check=buf[-1].numpy().copy()
    assert np.all(check==.96875)
    second=timing(f)
    runs=[]
    for n in [256,65536,1048576]:
        once,(x,v,a,y)=particle(n)
        for _ in range(3):once()
        t=time.perf_counter_ns()
        wp.capture_begin(device=dev)
        for _ in range(8):once()
        graph=wp.capture_end(device=dev)
        overhead=(time.perf_counter_ns()-t)/1000
        def steps():
            for _ in range(8):once()
        def replay():wp.capture_launch(graph)
        replay()
        assert np.all(y.numpy()==.96875)
        x.fill_(2.)
        replay()
        assert np.all(y.numpy()==1.96875)
        methods=[('direct',steps),('recorded',replay)]
        rec={'n':n,'direct':[],'recorded':[],'build_us':overhead}
        for i in range(9):
            if i%2:methods.reverse()
            for key,g in methods:rec[key].append(timing(g,20 if n<1000000 else 3))
        runs.append(rec)
    args=[wp.array(np.array(row,dtype=np.float32),requires_grad=True) for row in [[1.,.01,.5],[-.5,-1.,1.],[2.,0.,-2.]]]
    result=wp.zeros(3,dtype=float,requires_grad=True)
    loss=wp.zeros(1,dtype=float,requires_grad=True)
    tape=wp.Tape()
    with tape:
        wp.launch(kernel.advance,3,inputs=[*args,h],outputs=[result])
        wp.launch(kernel.quadratic,3,inputs=[result],outputs=[loss])
    tape.backward(loss=loss)
    grad=dict(y=result.numpy().tolist(),loss=loss.numpy().item(),adj=[t.grad.numpy().tolist() for t in args])
    # Illustrate the lifetime of a primal that must still exist when replaying its adjoint.
    bad=[]
    for changed in [False,True]:
        u=wp.full(1,3.,dtype=float,requires_grad=True)
        w=wp.zeros(1,dtype=float,requires_grad=True)
        tape=wp.Tape()
        with tape:wp.launch(kernel.square,1,inputs=[u],outputs=[w])
        if changed:u.fill_(5.)
        tape.backward(loss=w)
        bad.append([w.numpy().item(),u.grad.numpy().item()])
    contacts=[]
    for span in [1,128]:
        worlds=2048
        per=np.zeros(worlds,dtype=np.int32)
        per[::span]=32*span
        end=np.cumsum(per)
        offsets=wp.array(np.r_[0,end].astype(np.int32))
        ids=wp.array(np.repeat(np.arange(worlds,dtype=np.int32),per))
        amount=wp.full(int(end[-1]),.125,dtype=float)
        target=wp.zeros(worlds,dtype=float)
        def chunks():wp.launch(kernel.by_world,worlds,inputs=[offsets,amount],outputs=[target])
        def scatter():
            target.zero_()
            wp.launch(kernel.by_pair,int(end[-1]),inputs=[ids,amount],outputs=[target])
        row=dict(span=span,total=int(end[-1]),busy=int((per>0).sum()),longest=int(per.max()))
        for k,fn in [('chunks',chunks),('scatter',scatter)]:
            fn()
            assert np.all(target.numpy()==per*.125)
            row[k]=[timing(fn,10) for _ in range(7)]
        contacts.append(row)
    return dict(version=wp.__version__,init=init,first=first,second=second,graph=runs,grad=grad,overwrite=bad,contacts=contacts)
def run():
    data=[]
    with tempfile.TemporaryDirectory(dir=ROOT/'.cache/follow',prefix='L54-') as tmp:
        for i in range(2):
            dst=Path(tmp)/f'run{i}.json'
            subprocess.run([sys.executable,str(Path(__file__).resolve()),'--process',str(dst)],
                          env=dict(os.environ,WARP_CACHE_PATH=tmp),check=True)
            data.append(json.loads(dst.read_text()))
    return dict(hash=hashlib.sha256(K.read_bytes()).hexdigest(),data=data)
def check(d):
    assert d['hash']==hashlib.sha256(K.read_bytes()).hexdigest()
    for r in d['data']:
        print(r['version'],r['init'],r['first'],r['second'],r['overwrite'])
        print(r['grad'])
        y=[.96875,0.,.59375]
        assert r['grad']['y']==y and r['grad']['loss']==sum(x*x/2 for x in y)
        assert r['grad']['adj']==[[x*a for x in y] for a in [1,.125,.015625]]
        for row in r['graph']:print(row['n'],row['build_us'],*[statistics.median(row[k]) for k in ('direct','recorded')])
        for row in r['contacts']:
            assert row['total']==65536
            print(row['span'],*[statistics.median(row[k]) for k in ('chunks','scatter')])
if __name__=='__main__':
    if '--process' in sys.argv:
        Path(sys.argv[-1]).write_text(json.dumps(worker()))
    else:
        saved='--records' in sys.argv
        d=json.loads(P.read_text()) if saved else run()
        check(d)
        if not saved:P.write_text(json.dumps(d,indent=2)+'\n')
