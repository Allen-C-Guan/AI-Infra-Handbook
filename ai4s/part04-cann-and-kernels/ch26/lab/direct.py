"""Inspect guarded intermediate results on one assigned device. Not the public operator."""
from plan import *
import ctypes as c
from pathlib import Path

def snapshot(binary):
    files=('cpu/cpu_ascend910B1','cpu/cpu_ascend950pr_9599','dav-2201.so','dav-3510.so','dav-2201.o','dav-3510.o')
    a=Path(binary)
    tags=dict(reversed(line.split())for line in (a/'sha256.txt').read_text().splitlines())
    assert set(tags)==set(files)and all(sha((a/f).read_bytes())==tags[f]for f in files)
    return dict(build=tags,tool=(a/'bisheng.txt').read_text().splitlines()[:3],
        gxx=(a/'gxx.txt').read_text().splitlines()[0],source={f:sha(Path(__file__).with_name(f).read_bytes())
        for f in ('receive.cpp','twin_main.h','build.sh','CMakeLists.txt')})

def entry(folder):
    f=c.CDLL(str(Path(folder).resolve()/'dav-3510.so')).send26
    f.argtypes=[c.c_void_p]*4+[c.c_uint64]+[c.c_int]*6+[c.POINTER(c.c_int)]
    f.restype=c.c_int
    return f

def check_launch(a,y,s,p,phase):
    e=N if phase==3 else E;rows=E if phase==3 else N
    if not isinstance(p,Plan) or phase not in (0,1,2,3):raise ValueError('configuration')
    if phase in (1,2)and p.cut<0:raise ValueError('no partials')
    copies=len(a)//e
    if not 1<=copies<=LIMIT:raise ValueError('batch')
    for k,v,n in [('x',a,e),('y',y,rows),('temp',s,4)]:
        if v.device.type!='npu' or v.device.index!=t.npu.current_device():raise ValueError(k+' device')
        if v.dtype!=t.float32 or v.shape!=(copies*n,F) or not v.is_contiguous():raise ValueError(k+' layout')
        if v.storage_offset()%8 or v.requires_grad:raise ValueError(k+' offset or grad')
    if len({v.untyped_storage().data_ptr()for v in (a,y,s)})!=3:raise ValueError('unverified alias')
    return copies

def send(f,a,y,s,p,phase=0):
    copies=check_launch(a,y,s,p,phase)
    st=t.npu.current_stream()
    for v in a,y,s:v.record_stream(st)
    ptr=st.npu_stream
    loc=c.c_int()
    rc=f(ptr,a.data_ptr(),y.data_ptr(),s.data_ptr(),word(p.ptr),copies,p.mode,p.cut,
         int(p.rotate),p.teams,phase,c.byref(loc))
    if rc:raise RuntimeError(f"direct phase={phase} stage={loc.value} plan={p} status={rc}")
def guarded(f,p,host,dev):
    x,ids,h=host;copies=len(h)//N
    assert ids.tolist()==receiver(p.ptr,copies)
    expected,dx=reference(host)
    bx,a=guard(x.numel(),device=dev);by,z=guard(h.numel(),device=dev)
    bh,up=guard(h.numel(),device=dev);bd,back=guard(x.numel(),device=dev)
    bs,s=guard(4*copies*F,device=dev)
    a.copy_(x);up.copy_(h)
    partial=t.full((4*copies,F),-4093.)
    first=None
    if p.cut<0:send(f,a,z,s,p)
    else:
        send(f,a,z,s,p,1)
        t.npu.synchronize()
        want=expected.clone();want[p.cut::8]=-4093.
        accept(by,want)
        for k in range(copies):
            _,partial[4*k:4*k+4]=replay(x[k*E:(k+1)*E],p)
        accept(bs,partial);first=digest(want)
        send(f,a,z,s,p,2)
    send(f,up,back,s,p,3)
    t.npu.synchronize()
    for got,ref in ((bx,x),(by,expected),(bs,partial),(bh,h),(bd,dx)):accept(got,ref)
    return dict(y=digest(z),dx=digest(back),initial=first,tmp=digest(s),protected=320)
def direct(root,dev,wait,seed):
    assert dev!='cpu'
    f=entry(sys.argv[3]);cases={}
    for i,name in enumerate(PATTERNS):
        group=cases[name]={}
        for copies in (1,3,17):
            host=make(name,copies,1)
            for mode in range(6):
                p=Plan(boundaries(name),mode,-1,mode!=5,1 if copies<17 else 4)
                for choice in ((p,p.split())if mode<5 else (p,)):
                    item=f'{copies}/{PIPE[mode]}/{choice.cut}'
                    print(name,item,flush=True)
                    group[item]=guarded(f,choice,host,dev)
    return dict(build=snapshot(sys.argv[3]),cases=cases)
if __name__=='__main__':serial(direct)
