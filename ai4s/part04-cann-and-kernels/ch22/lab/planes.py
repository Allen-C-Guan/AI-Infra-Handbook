"""Do not ask each real product to recover the same input planes."""
from spectral import *
from route import cpu_trace

def planes(x,weight,buffer=None):
    a=x[:,:,:len(weight)].permute(3,2,0,1).contiguous()
    real,imag=a.unbind(0)
    if buffer is not None and weight.requires_grad:raise ValueError("fixed parameters only")
    left,right=(weight.permute(3,0,1,2).contiguous() if buffer is None else buffer).unbind(0)
    z=t.stack((t.bmm(real,left)-t.bmm(imag,right),
               t.bmm(real,right)+t.bmm(imag,left)),dim=-1)
    return z.permute(1,2,0,3)

def planar(q,buffer=None):
    f=transform(q.x);z=planes(f,q.w,buffer)
    return restore(z,q.x.size(2))+local(q.x,q.local),f,z

def main(root,dev,wait,seed):
    jobs={};tracejobs={};errors={}
    for m in (16,128):
        cpu=batch(m=m);ref=correct(cpu);q=cpu.move(dev)
        f=transform(q.x);buf=q.w.permute(3,0,1,2).contiguous()
        for k,fn,op in (
            ('view',layer,lambda x,w:mix(x,w,'view')),
            ('plane',planar,planes),
            ('stored',lambda a,p=buf:planar(a,p),lambda x,w,p=buf:planes(x,w,p))):
            s=k+str(m)
            errors[s]=audit(q,fn,ref,grad=k!='stored')
            fnmix=lambda x=f,w=q.w,o=op:o(x,w)
            jobs['mix_'+s]=fnmix
            jobs['infer_'+s]=lambda a=q,fun=fn:fun(a)[0]
            if k!='stored':jobs['train_'+s]=lambda a=q,fun=fn:train(a,fun)
            if m==16:
                tracejobs[k]=fnmix
                tracejobs['infer_'+k]=jobs['infer_'+s]
    z=timing(jobs,wait,seed,31)
    if dev=='cpu':ev={k:cpu_trace(v)for k,v in tracejobs.items()}
    else:ev=profile(tracejobs,root/'trace',4,seed)
    return dict(errors=errors,times=z,events=ev)
if __name__=='__main__':serial(main)
