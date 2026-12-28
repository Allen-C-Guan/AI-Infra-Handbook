"""One work group reads each contiguous packet of 64 source rows before local selection."""
from shared import *
import ctypes as c

def maps(loops,reuse):
    if loops not in (1,16,32):raise ValueError('unsupported packet count')
    packets=64*loops
    g=np.random.default_rng(1951)
    order=np.tile(np.arange(64,dtype=np.int64),2)
    local=np.stack([g.permutation(order) for _ in range(1 if reuse else packets)])
    ix=local+64*np.arange(packets)[:,None]
    return local,ix.reshape(-1)

def encode(local):
    if local.ndim!=2 or local.shape[1]!=128 or local.dtype!=np.int64:raise ValueError('host rows')
    if local.min()<0 or local.max()>=64:raise ValueError('outside local packet')
    return (4*(37*local[:,:,None]+np.arange(37))).astype(np.int32).reshape(-1)
def verify(lut,size):
    if lut.dtype!=np.int32 or lut.shape!=(size,)or not lut.flags['C_CONTIGUOUS']:raise ValueError('wrong byte table')
    if lut.min()<0 or lut.max()>=64*37*4 or (lut%4).any():raise ValueError('unaligned or out of bounds')
def prototype(loops,shared):
    local,ix=maps(loops,shared);p=len(ix)//128
    off=encode(local);verify(off,128*37*(1 if shared else p))
    x=np.arange(p*64*37,dtype=np.float32).reshape(-1,37)
    pair=off.reshape(len(local),-1)//4
    y=np.take_along_axis(x.reshape(p,-1),pair,axis=1)
    assert np.array_equal(x[ix],y.reshape(-1,37))
    return dict(head=off[:8].tolist(),bytes=off.nbytes,rows=ix[:6].tolist(),
        table=sha(off.tobytes()),expect=sha(y.tobytes()),index_bytes=ix.nbytes)
def bind(lib,loops,same,host,x,guarded):
    # Do not accept arbitrary addresses or externally supplied device byte offsets.
    verify(host,128*37*(1 if same else 64*loops))
    assert loops in (1,16,32)
    off=t.from_numpy(host).npu()
    out=guarded[32:-32].view(-1,37)
    for v,n,dtype in [(x,64*loops*64*37,t.float32),(out,64*loops*128*37,t.float32),
                       (off,len(host),t.int32)]:
        if (v.device!=t.device('npu:0')or v.data_ptr()%32 or v.numel()!=n or not v.is_contiguous()
            or v.dtype!=dtype or v.requires_grad):raise ValueError('unexpected device tensor')
    stream=t.npu.current_stream()
    ptr=[stream.npu_stream,x.data_ptr(),off.data_ptr(),out.data_ptr()]
    def call():
        # Retain references on the same stream until its caller has synchronized.
        _=(off,stream,x)
        if lib.launch19(*ptr,loops,int(same)):raise RuntimeError('launch failed')
        return out
    return call
def job(root,lib,loops,seed):
    count=64*loops
    x0=t.arange(count*64*37,dtype=t.float32).reshape(-1,37)
    x=x0.npu()
    gen=np.random.default_rng(1952)
    order=t.from_numpy(gen.permutation(count*128))
    perm=order.argsort()  # incoming positions -> canonical packet positions
    inverse=perm.npu()
    wait=t.npu.synchronize
    jobs={};truth={};sigs={};buffers={};actual={}
    def register(k,fn,v):
        jobs[k]=fn;truth[k]=v
    def install(name,same):
        local,ix=maps(loops,same)
        idx=t.from_numpy(ix).npu()
        other=t.from_numpy(ix[perm.numpy()]).npu()
        box=t.full((len(ix)*37+64,),-999.,device='npu')
        target=x0[t.from_numpy(ix)]
        candidate=bind(lib,loops,same,encode(local),x,box)
        buffers[name]=box
        out=box[32:-32].view(-1,37)
        register(name+'_native',lambda:t.index_select(x,0,idx,out=out),target)
        register(name+'_tile',candidate,target)
        register(name+'_random',lambda:x.index_select(0,other),target[perm])
        register(name+'_restore',lambda:candidate().index_select(0,inverse),target[perm])
        sigs[name]=prototype(loops,same)
    install('same',True);install('many',False)
    for k,fn in jobs.items():
        box=buffers[k.split('_')[0]]
        box.fill_(-999);wait()
        a=fn();wait();check(a,truth[k])
        actual[k]=info(a)
        assert bool((box[:32]==-999).all()and(box[-32:]==-999).all())
        if k.endswith(('tile','native')):
            x.neg_();wait();check(fn(),-truth[k]);wait();x.neg_();wait()
    clock=timing(jobs,wait,seed,31,repeat=16)
    # Match allocation on the random-order end-to-end comparison. One kept packet buffer is required.
    prof=profile(jobs,root/('trace'+str(loops)),n=9,seed=seed)
    for k,fn in jobs.items():
        wait();check(fn(),truth[k]);wait()
    check(x,x0)
    print('PACKET',loops,clock['median'],flush=True)
    return dict(loops=loops,evidence=sigs,outputs=actual,clock=clock,profile=prof,packets=count)
def main(folder,seed):
    dev,wait,meta=setup(True)
    root=Path(folder).resolve()
    lib=c.CDLL(str(root/'packet.so'));lib.launch19.argtypes=[c.c_void_p]*4+[c.c_int]*2
    lib.launch19.restype=c.c_int
    record=dict(about=meta,code=sha(Path(__file__).with_name('packet.asc').read_bytes()),
        lib=sha((root/'packet.so').read_bytes()),compiler=(root/'version.txt').read_text().splitlines()[:3],
        results=[job(root,lib,k,seed+k)for k in (1,16,32)])
    save(root/'packet.json',record)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
