"""Keep the node features fixed. Separate the degree computation or append a column."""
from sequence import *
from routes import backend

def choose(x,w,z,apply,kind):
    a=values(w,z)
    if kind=='one':return augmented(x,lambda v:apply(z,a,v))
    if kind=='pad':
        f=x.size(1)
        total=64 if f<64 else 128
        u=t.cat((x,x.new_ones((len(x),1)),x.new_zeros((len(x),total-f-1))),1)
        out=apply(z,a,u)
        return out[:,:f]-out[:,f:f+1]*x
    if kind=='degree':
        degree=a.new_zeros(len(x)).index_add_(0,z.row,a)
        return apply(z,a,x)-degree[:,None]*x
    raise ValueError(kind)
def static(q,z,apply):
    a=values(q.w,z)
    degree=a.new_zeros(len(q.x)).index_add_(0,z.row,a)
    return {'one':lambda v:augmented(v,lambda u:apply(z,a,u)),
            'degree':lambda v:apply(z,a,v)-degree[:,None]*v}

def one(n,f,apply,seed,dev,wait):
    host=mesh(n,f);q=host.on(dev);truth=gold(host)
    z=plan(q.s,q.d,n)
    audit(Table(*(v.cpu() for v in z)),host)
    clock={};capture={}
    const=static(q,z,apply)
    for fn in const.values():check(fn(q.x),truth[0])
    clock['fixed']=timing({k:lambda fn=fn:fn(q.x)for k,fn in const.items()},wait,seed,31)
    ops={k:lambda x,w,mode=k:choose(x,w,z,apply,mode) for k in ('one','degree','pad')}
    ops['mixed']=lambda x,w:edges(x,q.s,q.d,w,'mixed')
    ops['view']=lambda x,w:edges(x,q.s,q.d,w,'view')
    for fn in ops.values():
        check(fn(q.x,q.w),truth[0]);check(run(fn,q),truth)
    fw={k:lambda fn=fn:fn(q.x,q.w) for k,fn in ops.items()}
    bw={k:lambda fn=fn:run(fn,q) for k,fn in ops.items()}
    for j,(tag,jobs)in enumerate([('infer',fw),('train',bw)]):
        clk=clock[tag]=timing(jobs,wait,seed+j+1,31)
        print('WIDTH',n,f,tag,clk['median'],flush=True)
        for k in ('one','degree','pad'):capture[f'{n}_{f}_{tag}_{k}']=jobs[k]
    return dict(input=host.stamp(),answer=[info(u)for u in truth],times=clock),capture

def main(folder,seed):
    root=Path(folder).resolve();root.mkdir()
    dev,wait,m=setup(True)
    apply,m['files']=backend('adapter')
    cap={};out=dict(about=m,seed=seed,cases={})
    specs=[(16384,f)for f in [37,63,64,65]]+[(65536,64)]
    if seed%2==0:specs.reverse()
    for i,(n,f)in enumerate(specs):
        r,jobs=one(n,f,apply,seed+5*i,dev,wait)
        cap.update(jobs);out['cases'][f'{n}_{f}']=r
    out['trace']=profile(cap,root/'raw',4,seed)
    save(root/'width.json',out)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
