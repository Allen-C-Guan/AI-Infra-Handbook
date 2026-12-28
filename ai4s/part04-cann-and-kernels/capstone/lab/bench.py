"""First build, per-request rebuild, frozen inference and trainable requests."""
from ring import *
from clocks import serial
from trials import measure
cases={'single':(8,70,1),'fleet':(8,70,512),'crowd':(128,1024,2),'long':(512,128,2)}
def run(root,dev,wait,seed):
    on='npu'in dev
    libraries=open_fan(sys.argv[3]) if on else None
    observed={};watch={}
    for i,(label,(n,p,b))in enumerate(cases.items()):
        data=sample(n,p,b)
        gold=manual(data)
        v=convert(data,dev)
        base,a,h,x,g=v
        top=Topology(base,n)
        names=methods(top,37)
        # Time descriptor formation separately, including the host construction and upload.
        def build(k):
            r=Route(k,top,x)
            return r.form(a,h)
        def pool(factory):
            return {k:lambda k=k:factory(k)for k in names}
        clock=seed+100*i
        table={'prepare':timing(pool(build),wait,clock,n=17)}
        sizes={};errors={};memory={}
        for k in names:
            r=Route(k,top,x)
            descriptor=r.form(a,h)
            sizes[k]=dict(frozen=storage(descriptor),index=storage((r.prep,r.index)))
            del r,descriptor
        for j,task in enumerate(('infer','fresh','train'),1):
            methods0={k:family(v,k,task)for k in names}
            sequence=clock+11*j
            table[task]=timing(methods0,wait,sequence,n=17,warm=4)
            if on:memory[task]=measure(methods0,wait)
            errors[task]={k:check(f(),gold,task=='train')for k,f in methods0.items()}
            if on and task!='fresh':
                selected={'fleet':names,'crowd':['one','two','factor_fft','edge_fft'],'long':['one','lag','factor','factor_fft','edge_fft']}.get(label,[])
                for k in selected:watch[label+'_'+task+'_'+k]=methods0[k]
        observed[label]=dict(spec=[n,p,b],shape=list(x.shape),inputs=[info(z)for z in data[1:]],
           cells=list(base),sizes=sizes,memory=memory,errors=errors,times=table)
        print(label,{m:min(tm['median'],key=tm['median'].get)for m,tm in table.items()},flush=True)
    events=profile(watch,root/'trace',2,seed) if on else None
    return dict(cases=observed,events=events,library=libraries)
if __name__=='__main__':serial(run)
