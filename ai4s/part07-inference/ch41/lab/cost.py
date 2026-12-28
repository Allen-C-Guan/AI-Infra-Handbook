"""Real table reuse over a finite series. No unverified async publication."""
import torch as t
import time,hashlib,random
from pool import Pool,Busy

now=time.perf_counter_ns
class Read:
    def __init__(self):
        self.raw=t.npu.Event()
        self.raw.record(t.npu.current_stream())
        self.recorded=True
    def ready(self):return self.raw.query()

def inputs(n,seed,dev):
    # A and B have equal shapes. All four arrays are resident before the trial.
    base=t.randint(-8,9,(n,2),generator=t.Generator().manual_seed(seed)).float()
    host={'A':base,'B':base.flip(0)+1,'C':-base}
    raw={k:v.to(dev)for k,v in host.items()}
    w=t.tensor([[1.,1.],[2.,-1.]],device=dev)
    return host,raw,w
def encode(x,w,heavy):
    if not heavy:return x+1
    d=x.roll(-1,0)-x
    if heavy==2:
        for _ in range(6):d=t.relu(d@w+x)*.5
    return d@w
def expected(x,heavy):
    if not heavy:return x+1
    v=t.cat([x[1:],x[:1]])-x
    def transform(v):return t.stack((v[:,0]+2*v[:,1],v[:,0]-v[:,1]),1)
    if heavy==2:
        for _ in range(6):v=t.maximum(transform(v)+x,t.zeros_like(x))/2
    return transform(v)
def payload(x):return x.numel()*x.element_size()
def test(n,heavy,seq,seed,dev):
    host,raw,w=inputs(n,seed,dev)
    gold={k:expected(x,heavy)for k,x in host.items()}
    device=dev!='cpu'
    sync=t.npu.synchronize if device else lambda:None
    sync()
    data=n*8;workspace=(3 if heavy else 0)*data
    names=['direct','one','two','scan','stage','hold']
    def run(label,detail=False):
        cap={'direct':0,'one':1,'two':2,'scan':2,'stage':2,'hold':2}[label]
        builds=0;waits=0;copies=0;parts=[];out=[]
        sync()
        if device:
            base=t.npu.memory_allocated();t.npu.reset_peak_memory_stats()
        a=now()
        held={}
        cache=Pool(data*cap+workspace)if cap else None
        for i,k in enumerate(seq):
            x=raw[k]
            if detail:sync();u=now()
            start=builds
            if label=='scan':
                # Scan just the component that can change in this controlled input.
                key=hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest()
                copies+=payload(x)
            else:key=k
            if detail:sync();v=now()
            def build():
                nonlocal builds
                builds+=1
                ret=encode(x,w,heavy)
                if cap:sync()
                return ret
            if label=='hold' and key in held:
                code=held[key].value()
            elif cap:
                if label=='hold' and len(held)==cap:
                    sync();waits+=1
                    for old in held.values():old.release()
                    held.clear()
                while True:
                    try:lease=cache.fetch(0,key,data,workspace,build);break
                    except Busy:
                        if not device:raise
                        sync();waits+=1
                        if waits>len(seq):raise RuntimeError('unaffordable reservation')
                code=lease.value()
                if label=='hold':held[key]=lease
            else:code=build()
            if detail:sync();z=now()
            if label=='stage':
                code=code.clone();copies+=data
            out.append(code+(i+1))
            if cap and label!="hold":lease.release(Read()if device else None)
            del code
            if detail:
                sync();end=now()
                parts.append([k,builds-start,(v-u)/1e3,(z-v)/1e3,(end-z)/1e3,
                    cache.view()['used']if cache else 0])
        b=now()
        sync()
        for old in held.values():old.release()
        c=now()
        high=t.npu.max_memory_allocated()-base if device else None
        final=cache.view() if cap else {}
        for i,(x,k)in enumerate(zip(out,seq,strict=True)):
            assert t.equal(x.cpu(),gold[k]+(i+1))
        assert not cap or builds==final['stats']['builds']
        return [(b-a)/1e3,(c-a)/1e3,high,builds,waits,copies],parts,final
    rng=random.Random(seed+n+int(heavy))
    order=names[:];rng.shuffle(order)
    first={k:run(k)[0]for k in order}
    samples={k:[]for k in names};orderlog=[]
    for j in range(-2,13):
        rng.shuffle(order)
        if j>=0:orderlog.append(order[:])
        for k in order:
            v=run(k)[0]
            if j>=0:samples[k].append(v)
    detail={k:run(k,True) for k in names}
    return dict(n=n,heavy=heavy,sequence=seq,data=data,workspace=workspace,first=first,warm=2,
                samples=samples,order=orderlog,detail=detail)
def jobs(dev,seed):
    return {k:test(n,h,s,seed,dev)for k,n,h,s in [
      ('tiny',16,True,'AAAABBBBBAAA'),('medium',4096,True,'AAAABBBBBAAA'),
      ('wide',65536,True,'AAAABBBBBAAA'),('cheap',65536,False,'AAAABBBBBAAA'),
      ('deep',4096,2,'AAAABBBBBAAA'),('alternating',4096,True,'ABABABABABAB'),('churn',4096,True,'ABCABCABCABC')]}

def fourier(seed):
    # One new process, no other users, enough room. Read size without inferring hit latency.
    from torch_npu.npu.backends import fft_plan_cache as c
    old=c.max_size;t.npu.synchronize()
    out=[]
    g=t.Generator().manual_seed(seed)
    source=t.randint(-3,4,(2,512),generator=g).float()
    try:
        c.clear();c.max_size=10
        for kind,raw,scale in [('A',source,'backward'),('B',-source,'backward'),
                    ('small',source[:1],'backward'),('scale',source,'ortho'),('length',source[:,:-1].contiguous(),'backward')]:
            x=raw.to('npu:0')
            t.npu.synchronize()
            before=c.size
            y=t.fft.rfft(x,norm=scale)
            t.npu.synchronize()
            err=float((y.cpu().to(t.complex128)-t.fft.rfft(raw.double(),norm=scale)).abs().max())
            assert err<.02
            out.append([kind,before,c.size,raw.shape[0],raw.shape[1],scale,y[0,0].real.item(),err])
        return dict(default=old,rows=out)
    finally:
        t.npu.synchronize();c.clear();c.max_size=old
