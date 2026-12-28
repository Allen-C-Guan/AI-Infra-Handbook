"""One layer, all requested gradients. Wider cases reuse the same low coefficients."""
from spectral import *

def families(q,tables):
    out={k:(lambda p,k=k:layer(p,k))for k in ('wide','narrow','view','block','native')}
    out['short']=lambda p:layer(p,'view','short')
    out['partial']=lambda p:partial(p,tables)
    out['pblock']=lambda p:partial(p,tables,'block')
    ready=pack(q.w)
    fixed={'fixed':lambda p:layer(p,'block','pad',ready),
           'pfixed':lambda p:partial(p,tables,'block',ready)}
    return out,fixed

def one(n,m,dev,wait,seed):
    cpu=batch(n,m);q=cpu.move(dev);ref=correct(cpu)
    tables=basis(n,m,dev);calls,fixed=families(q,tables)
    errors={};reject={};replay={}
    full={};fw={};labels={}
    for name,fn in {**calls,**fixed}.items():
        try:
            training=name in calls
            short=name in ('partial','pblock','pfixed')
            errors[name]=audit(q,fn,ref,prefix=short,grad=training)
            if training:full[name]=lambda f=fn:train(q,f)
            fw[name]=lambda f=fn:f(q)[0]
            labels[name]=[stamp(z)for z in fn(q)]
        except (RuntimeError,TypeError) as e:
            if name!='native':raise
            reject[name]=str(e).splitlines()[0][:420]
    times={'infer':timing(fw,wait,seed,23),'train':timing(full,wait,seed+100,23)}
    x,w,v,h=q
    f=transform(x);z=mix(f,w,'view')
    single={'R':lambda:transform(x),'I':lambda:restore(z,n),'local':lambda:local(x,v),
            'view':lambda:mix(f,w,'view'),'wide':lambda:mix(f,w,'wide'),
            'narrow':lambda:mix(f,w,'narrow'),'block':lambda:mix(f,w,'block'),
            'pack':lambda:pack(w),'project':lambda:project(x,tables[0]),
            'basis':lambda:basis(n,m,dev)}
    times['parts']=timing(single,wait,seed+200,23)
    # A new input, identical coefficient tables. Measure the damage of a stale spectrum.
    p=batch(n,m,frame=1);new=p.move(dev)
    target=correct(p)
    for k in ('partial','view','fixed','pfixed'):
        replay[k]=diff((calls|fixed)[k](new)[0],target[0])
    wrong=restore(z,n)+local(new.x,v)
    replay['stale']=diff(wrong,target[0],None)
    replay['truncate']=diff(local(q.x,v),ref[0],None)
    return dict(inputs=cpu.records(),labels=labels,ref=[info(r)for r in ref],
                reject=reject,errors=errors,times=times,replay=replay,basis=[stamp(k)for k in tables])

def main(root,dev,wait,seed):
    cases={}
    for i,(n,m) in enumerate([(512,128),(512,16),(512,4),(512,256),(513,16)]):
        tag=f'{n}_{m}'
        cases[tag]=one(n,m,dev,wait,seed+i)
        print(tag,cases[tag]['times']['infer']['median'],cases[tag]['times']['train']['median'],flush=True)
    return dict(cases=cases)
if __name__=='__main__':serial(main)
