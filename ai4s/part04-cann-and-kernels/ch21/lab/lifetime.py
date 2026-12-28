"""From a new topology to the last completed result. Distinct values, deliberate invalidation."""
from sequence import *
def series(qs,k,api,count,kind):
    base=qs[0];n=len(base.x)
    route=k.split('_')[0]
    if route in ('row','view','mixed'):
        f=implementation(base,api,route)
    elif route=='once':
        p=plan(base.s,base.d,n)
        if kind=='hold':f=implementation(base,api,'static',p)
        else:f=implementation(base,api,'update',p)
    elif route=='fast':
        p=plan(base.s,base.d,n)
        f=implementation(base,api,'sampled',p,transpose(p))
    elif route=='each':f=None
    else:raise ValueError(k)
    for i in range(count):
        q=qs[i%len(qs)]
        if route=='each':f=implementation(q,api,'full')
        if kind=='train':result=train(f,q)
        elif kind=='hold':result=f(q.x,base.w)
        else:result=f(q.x,q.w)
    return result

def run_one(n,f,seed,api,dev,wait,steps):
    hosts=[mesh(n,f,i)for i in range(3)]
    qs=[q.on(dev)for q in hosts]
    for q in qs[1:]:assert t.equal(q.s,qs[0].s)and t.equal(q.d,qs[0].d)
    out=dict(inputs=[q.stamp()for q in hosts],windows={},refs={})
    order=0
    for mode in ('hold','change','train'):
        expected=[upstream(q) if mode=='train' else gold(q._replace(w=hosts[0].w)if mode=='hold'else q)[:1]for q in hosts]
        out['refs'][mode]=[[info(v)for v in group]for group in expected]
        names=['row','mixed','view','once','each']
        if mode=='train' and api=='csr':names.append('fast')
        for count in steps:
            jobs={k:lambda key=k:series(qs,key,api,count,mode)for k in names}
            for fn in jobs.values():check(fn(),expected[(count-1)%3]);wait()
            # No cross-request plan cache: building the plan is inside each once or fast timed run.
            clk=timing(jobs,wait,seed+order,n=17,repeat=1,warm=3)
            out['windows'][mode+'_'+str(count)]=clk
            order+=1
            print('LIFE',api,n,mode,count,clk['median'],flush=True)
    return out

def changing(dev,wait,api,seed):
    n=1024
    hs=[mesh(n,37,i,i) for i in range(3)]
    qs=[q.on(dev)for q in hs]
    a,b=[plan(q.s,q.d,n)for q in qs[:2]]
    assert t.equal(a.ptr,b.ptr) and not t.equal(a.col,b.col)
    stale=product(qs[1].x,qs[1].w,a,api);right=gold(hs[1])[0]
    diff=(stale.cpu()-right).abs()
    assert diff.max()>0
    def change(k):
        for q in qs:
            f=implementation(q,api,k)
            y=f(q.x,q.w)
        return y
    js={k:lambda m=k:change(m) for k in ('mixed','row','view','full')}
    for fn in js.values():check(fn(),gold(hs[-1])[0]);wait()
    return dict(stale_max=diff.max().item(),stale_count=int((diff!=0).sum()),a=[info(v) for v in a],
        b=[info(v) for v in b],clock=timing(js,wait,seed+70,n=17))
def main(folder,seed,api):
    root=Path(folder).resolve();root.mkdir()
    dev,wait,m=setup(api!='csr')
    if api!='csr':
        from routes import backend
        _,m['files']=backend(api)
    out=dict(about=m,api=api,seed=seed,cases={})
    specs=[(128,37,[1,2,3,4,8]),(1024,37,[1,2,3,4,8])]if api=='csr'else [(4096,37,[1,2,4,8]),(16384,37,[1,2,4,8])]
    if seed%2==0:specs.reverse()
    for j,(n,f,steps) in enumerate(specs):
        rec=out['cases'][str(n)]=run_one(n,f,seed+30*j,api,dev,wait,steps)
        save(root/(str(n)+'.json'),rec)
    out['different']=changing(dev,wait,api,seed)
    save(root/'lifetime.json',out)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),sys.argv[3])
