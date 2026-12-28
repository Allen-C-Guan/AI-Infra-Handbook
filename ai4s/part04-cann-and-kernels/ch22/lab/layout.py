"""Hold the work fixed. Move or omit one materialization and follow the consumer."""
from spectral import *
from route import cpu_trace,mem_trace

def inspect_jobs(q,dev):
    x,w,v,h=q;n=x.size(2);m=w.size(0)
    a=q._replace(x=interleave(x))
    f=transform(x)
    z=mix(f,w,'view')
    tab=basis(n,m,dev)
    def from_interleaved():
        return layer(a._replace(x=a.x.contiguous()))[0]
    def staged():
        return layer(q._replace(x=interleave(x)))[0]
    def band(tag):
        if tag=='wide':return f.permute(2,0,1,3).contiguous()[:m]
        b=f[:,:,:m].permute(2,0,1,3)
        if tag=='narrow':return b.contiguous()
        return b
    jobs={'view':lambda:band('view'),'wide':lambda:band('wide'),'narrow':lambda:band('narrow'),
        'mix_view':lambda:mix(f,w,'view'),'mix_wide':lambda:mix(f,w,'wide'),
        'mix_narrow':lambda:mix(f,w,'narrow'),'separate_block':lambda:mix(f,w,'block'),
        'pad':lambda:restore(z,n),'short':lambda:restore(z,n,'short'),
        'R':lambda:transform(x),'R_inter':lambda:transform(a.x),'R_copy':lambda:transform(a.x.contiguous()),
        'copy':lambda:a.x.contiguous(),'base':lambda:layer(q)[0],
        'consume':lambda:layer(a)[0],'normalize':from_interleaved,'arrange':staged,
        'direct':lambda:partial(q,tab)[0],'full':lambda:train(q,layer),
        'dfull':lambda:train(q,lambda l:partial(l,tab))}
    return jobs,a,f

def main(root,dev,wait,seed):
    cpu=batch();ref=correct(cpu);q=cpu.move(dev)
    jobs,a,f=inspect_jobs(q,dev)
    records={};checks={}
    for name,job in jobs.items():
        y=job()
        if isinstance(y,tuple):
            checks[name]=[diff(i,j)for i,j in zip(y,(ref[0],*ref[3:]),strict=True)]
            continue
        records[name]=dict(**stamp(y),shares_f=y.untyped_storage().data_ptr()==f.untyped_storage().data_ptr())
        if name in ('view','wide','narrow'):target=ref[1][:,:,:16].permute(2,0,1,3)
        elif name in ('pad','short'):target=ref[0]-local(cpu.x.double(),cpu.local.double())
        elif name.startswith('mix') or name=='separate_block':target=ref[2]
        elif name.startswith('R'):target=ref[1]
        elif name=='copy':target=cpu.x
        else:target=ref[0]
        checks[name]=diff(y,target)
    grads={name:audit(a,lambda u:layer(u,name),ref)for name in ('wide','view','narrow','block')}
    tm=timing(jobs,wait,seed,25)
    if dev=='cpu':memory={k:cpu_trace(job)for k,job in jobs.items()}
    else:memory={k:mem_trace(job,wait)for k,job in jobs.items()if k not in ('full','dfull')}
    log=profile(jobs,root/'trace',3,seed)if dev!='cpu'else None
    return dict(records=records,checks=checks,grad=grads,inputs=[stamp(q.x),stamp(a.x),stamp(f)],
                times=tm,memory=memory,events=log)
if __name__=='__main__':serial(main)
