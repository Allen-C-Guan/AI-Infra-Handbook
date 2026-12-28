"""A controlled gradient for each boundary and the tasks inside the measured call."""
from clocks import *
def data(n,shape=(2,4)):
    r=t.Generator().manual_seed(n+109)
    def draw(length,complex=False):
        return t.randn((*shape,length),generator=r,dtype=t.complex64 if complex else t.float32)
    return draw(n),draw(n//2+1,True),draw(n),draw(n//2+1,True)

def direct(a):
    x,u,h,v=a;n=x.size(-1)
    x=x.detach().requires_grad_();u=u.detach().requires_grad_()
    r=t.fft.rfft(x,norm='ortho')
    i=t.fft.irfft(u,n=n,norm='ortho')
    return (r,i,t.autograd.grad(i,u,h)[0],t.autograd.grad(r,x,v)[0])

def steps(a):
    x,u,h,v=a;n=x.size(-1)
    x=x.detach().requires_grad_();u=u.detach().requires_grad_()
    r=t.fft.rfft(x,norm='ortho')
    i=t.fft.irfft(u,n=n,norm='ortho')
    return dict(R=lambda:t.fft.rfft(x,norm='ortho'),I=lambda:t.fft.irfft(u,n=n,norm='ortho'),
                dI=lambda:t.autograd.grad(i,u,h,retain_graph=True)[0],
                dR=lambda:t.autograd.grad(r,x,v,retain_graph=True)[0])

def cpu_trace(fn):
    with t.profiler.profile(activities=[t.profiler.ProfilerActivity.CPU],
           record_shapes=True,profile_memory=True)as pr:
        answer=fn()
    def parents(q):
        wh=[]
        while q.cpu_parent:
            q=q.cpu_parent;wh.append(q.name)
        return wh
    return [dict(name=q.name,shape=q.input_shapes,parents=parents(q),
                 delta=q.cpu_memory_usage,own=q.self_cpu_memory_usage)
            for q in pr.events()if q.name.startswith(('aten::','Fft','autograd::'))]

def mem_trace(fn,wait):
    t.npu.reset_peak_memory_stats()
    wait();a=t.npu.memory_allocated();res=fn();wait()
    return [t.npu.max_memory_allocated()-a,t.npu.memory_allocated()-a,stamp(res)]

def main(root,dev,wait,seed):
    cases={};jobs={};mem={};types={};npu=dev!='cpu'
    reg={k:[line for line in t._C._dispatch_dump_table('aten::'+k).splitlines()
            if line.startswith(('CPU:','PrivateUse1:','AutogradCPU:','AutogradPrivateUse1:'))]
         for k in ('fft_rfft','_fft_r2c','_fft_c2r','_fft_c2c')}
    for n in (8,9,480,512,513):
        base=data(n)
        ref=direct(tuple(z.to(t.complex128 if z.is_complex()else t.float64) for z in base))
        q=tuple(z.to(dev)for z in base)
        calls=steps(q)
        r={}
        for (k,job),target in zip(calls.items(),ref,strict=True):
            y=job();error=diff(y,target)
            r[k]=dict(answer=stamp(y),error=error,
                      start=t.view_as_real(y[0,0,:5]).tolist() if y.is_complex() else y[0,0,:5].tolist())
            if n in (512,513):
                jobs[k+str(n)]=job
                mem[k+str(n)]=mem_trace(job,wait) if npu else cpu_trace(job)
        cases[n]=dict(ops=r,inputs=[info(v)for v in base])
    for dt in (t.float32,t.float16,t.bfloat16,t.float64):
        log={};tag='setup'
        try:
            x=data(512)[0].to(dev,dtype=dt).requires_grad_()
            tag='R';y=t.fft.rfft(x);wait();log['frequency']=stamp(y)
            tag='I';z=t.fft.irfft(y,n=512);wait();log['roundtrip']=diff(z,x,None)
            tag='backward';dz=t.ones_like(z)
            dx=t.autograd.grad(z,x,dz)[0];wait();log['dx']=diff(dx,dz,None)
        except (RuntimeError,TypeError) as e:
            log.update(rejected=tag,message=str(e).splitlines()[0][:420])
        types[str(dt)]=log
    times=timing(jobs,wait,seed,31)
    events=profile(jobs,root/'trace',4,seed) if npu else None
    return dict(cases=cases,reg=reg,memory=mem,dtypes=types,times=times,events=events)
if __name__=='__main__':serial(main)
