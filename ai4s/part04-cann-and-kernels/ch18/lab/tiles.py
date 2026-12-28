"""One device, exact contract. Validate the loader, per-row writes and a steady stream independently."""
from pathlib import Path
import torch as t
import ctypes as c
import json,os,sys,hashlib,time,random,statistics
from window import windows
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def save(file,data):
    with Path(file).open('x')as h:json.dump(data,h,indent=1,allow_nan=False)
def initialise():
    import torch_npu as ext
    if t.npu.device_count()!=1:raise RuntimeError('select one assigned board')
    t.npu.set_device(0)
    if '950DT' not in t.npu.get_device_name(0):raise RuntimeError('this program targets 950DT')
    t.npu.matmul.allow_hf32=False
    return ext
def ctypes_api(root):
    lib=c.CDLL(str(root/'tiles.so'))
    ptr=c.c_void_p
    lib.inspect18.argtypes=[ptr]*4+[c.c_int]*3
    lib.stream18.argtypes=[ptr]*3+[c.c_int]*3
    lib.inspect18.restype=lib.stream18.restype=c.c_int
    return lib
def valid(x,n):
    if x.shape!=(n,) or not x.is_contiguous() or x.dtype!=t.float32 or x.device!=t.device('npu:0') or x.requires_grad:
        raise ValueError('expected a flat contiguous buffer, exact length, no grad')
def layout(n,p,packed,lib):
    if (n,p) not in [(1,37),(3,37),(3,43),(8,37)]:raise ValueError('fixed launch sizes only')
    guard=32;size=n*p
    x=t.full((size+2*guard,),-881.)
    x[guard:guard+size].view(n,p)[:,:37]=t.arange(37*n).view(n,37)
    expected=t.full_like(x,-991.)
    expected[guard:guard+size].view(n,p)[:,:37]=t.arange(37*n).view(n,37)+1
    local=((n*37+7)//8)*8 if packed else n*40
    core=t.full((local,),-76.)
    if packed:core[:37*n]=t.arange(1,37*n+1)
    else:core.view(n,40)[:,:37]=t.arange(1,37*n+1).view(n,37)
    w=t.full((local+2*guard,),-771.)
    w[guard:-guard]=core
    src=x.npu();dst=t.full_like(src,-991.)
    seen=t.full_like(w,-771.).npu()
    valid(src,size+64);valid(dst,size+64);valid(seen,local+64)
    t.npu.synchronize()
    args=[t.npu.current_stream().npu_stream,*[v[guard:].data_ptr()for v in [src,dst,seen]]]
    if lib.inspect18(*args,n,int(packed),int(p!=37))!=0:raise ValueError()
    t.npu.synchronize()
    y=dst.cpu();z=seen.cpu()
    print('DUMP',n,p,packed,z[guard+35:guard+43].tolist(),flush=True)
    assert t.equal(src.cpu(),x) and t.equal(expected,y) and t.equal(z,w)
    return dict(rows=n,pitch=p,compact=packed,local=local,guard=guard,src=x.tolist(),dst=y.tolist(),witness=z.tolist())
def stream(lib,loops,ext,root,seed,reps=31):
    if loops not in (1,16):raise ValueError('loops')
    size=64*loops*128*37
    gen=t.Generator().manual_seed(409+loops)
    host=t.randint(-5000,5001,(size+64,),generator=gen).float()
    expect=t.full_like(host,-9001.)
    expect[32:-32]=host[32:-32]+1
    x=host.npu();y=t.full_like(x,-9001.)
    valid(x,size+64);valid(y,size+64)
    stream=t.npu.current_stream().npu_stream
    args=[stream,x[32:].data_ptr(),y[32:].data_ptr(),loops]
    wait=t.npu.synchronize
    jobs={f'{mode}{num}':(int(mode=='compact'),num)for mode in ('normal','compact')for num in (1,2)}
    def launch(k):
        if lib.stream18(*args,*jobs[k])!=0:raise ValueError('launch')
    batch=16
    def test(k,n):
        y.fill_(-9001.);wait()
        begin=time.perf_counter_ns()
        for _ in range(n):launch(k)
        sent=time.perf_counter_ns()
        wait();end=time.perf_counter_ns()
        assert t.equal(y.cpu(),expect)
        return [(sent-begin)/1000,(end-begin)/1000]
    rnd=random.Random(seed);order=list(jobs);rnd.shuffle(order)
    first={k:test(k,1)for k in order}
    series={k:[]for k in order};orders=[]
    for i in range(-4,reps):
        rnd.shuffle(order)
        if i>=0:orders.append(order.copy())
        for k in order:
            d=test(k,batch)
            if i>=0:series[k].append(d)
    assert t.equal(x.cpu(),host)
    med={k:statistics.median(s[1]for s in series[k])/batch for k in order}
    print('STREAM',loops,med,flush=True)
    pr=ext.profiler
    folder=root/('timeline'+str(loops))
    cfg=pr._ExperimentalConfig(profiler_level=pr.ProfilerLevel.Level1,aic_metrics=pr.AiCMetrics.PipeUtilization)
    calls=[]
    with pr.profile(activities=[pr.ProfilerActivity.CPU,pr.ProfilerActivity.NPU],experimental_config=cfg,
           on_trace_ready=pr.tensorboard_trace_handler(str(folder))):
        for repeat in range(11):
            rnd.shuffle(order)
            for k in order:
                with t.profiler.record_function('tiles/'+k):
                    launch(k);wait()
                calls.append(k)
    capture=windows(folder,'tiles/')
    tasks=capture['tasks']
    print('TASKS',len(tasks),[t['Type']for t in tasks[:5]],flush=True)
    assert len(tasks)==len(calls)
    assert [v['case']for v in tasks]==calls and all(v['Name']=='pipe_rows'for v in tasks)
    return dict(count=size,seed=seed,loops=loops,batch=batch,first=first,orders=orders,samples=series,median_us=med,
        reference=hashlib.sha256(expect.numpy().tobytes()).hexdigest(),**capture)
def main(root,seed,probe):
    ext=initialise()
    lib=ctypes_api(root)
    src=Path(__file__).resolve().with_name('tiles.asc')
    rec=dict(machine=t.npu.get_device_name(0),torch=t.__version__,ext=ext.__version__,file=sha(src),
         binary=sha(root/'tiles.so'),compiler=(root/'version.txt').read_text().splitlines()[:3],
         cases=[layout(n,p,c,lib) for n,p in [(1,37),(3,37),(3,43),(8,37)] for c in (False,True)])
    save(root/'layouts.json',rec)
    rec['runs']=[stream(lib,l,ext,root,seed+l,2 if probe else 31)for l in (1,16)]
    save(root/'result.json',rec)
if __name__=='__main__':main(Path(sys.argv[1]).resolve(),int(sys.argv[2]),'--probe'in sys.argv)
