"""A boundary that explicitly allows FP32 internals, retaining caller dtypes and full derivatives."""
from spectral import *

def execute(q,tag,tables,grad):
    a=q.leaves() if grad else q
    dev=a.x.device
    p=a.move('cpu' if tag=='host' else dev)
    z=partial(p,tables) if tag=='direct' else layer(p)
    y=z[0].to(device=dev,dtype=a.x.dtype)
    return (y,*t.autograd.grad(y,a[:3],a.h)) if grad else (y,)

def main(root,dev,wait,seed):
    out={}
    base=batch();tb=basis(512,16,dev)
    for dt in (t.float16,t.bfloat16):
        rounded=base.move(dtype=dt)
        ref=correct(rounded)
        q=rounded.move(dev,dtype=dt)
        errors={};jobs={}
        for k in ('promote','direct','host'):
            for trainable in (False,True):
                name=k+('_train' if trainable else '_infer')
                fn=jobs[name]=lambda method=k,g=trainable:execute(q,method,tb,g)
                ans=fn()
                expect=[ref[0]]+list(ref[3:]if trainable else ())
                assert all(a.dtype==dt and a.device==q.x.device for a in ans)
                err=[diff(a,b,None) for a,b in zip(ans,expect,strict=True)]
                assert max(i[1]for i in err)<(.001 if dt==t.float16 else .005)
                errors[name]=err
        out[str(dt)]=dict(errors=errors,times=timing(jobs,wait,seed,23),
            sizes=[v.numel()*v.element_size()for v in q])
    return dict(cases=out)
if __name__=='__main__':serial(main)
