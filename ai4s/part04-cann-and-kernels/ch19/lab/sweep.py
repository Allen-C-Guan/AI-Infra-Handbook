"""Vary the order of the same edges. Each case times all variants in an interleaved window."""
from engine import *
specs={'cross':(16384,37,'cross'),'ring':(16384,37,'mesh'),'shuffle':(16384,37,'shuffled'),
       'wide':(32768,64,'cross'),'tiny':(1024,37,'cross')}
def once(spec,dev,wait,seed,short=False):
    base=generate(*spec)
    expect=gold(base,True);yonly=gold(base,False)
    q=to(base,dev);g=inputs(q)
    modes=['raw','src','dst','local']
    paths={k:plan(q.s,q.d,k) for k in modes}
    entries={}
    for k,r in paths.items():
        if r.p is not None:
            cpu=plan(base.s,base.d,k)
            check(r,cpu)
            check(explicit(q,r),expect)
            check(local_restored(q,r),expect[0])
        check(train(g,r,True),expect)
        check(train(g,r,False),yonly)
        entries[k]=dict(s=stats(r.s),d=stats(r.d),bytes=sum(u.numel()*u.element_size()for u in r if u is not None),
              arrays=[info(u) for u in r if u is not None])
    v=paths['raw']
    frozen={k:apply(g,r,True) for k,r in paths.items()}
    for out in frozen.values():check(adj(g,out,True),expect[-2:])
    n=3 if short else 25
    result=dict(inputs=[info(x) for x in base],expected=[info(x) for x in expect],plans=entries,windows={})
    def bench(name,jobs,repeat=1):
        start=seed+len(result['windows'])
        a=result['windows'][name]=timing(jobs,wait,start,n,repeat)
        print(spec,name,{k:round(x,2)for k,x in a['median'].items()},flush=True)
    bench('build',{k:lambda z=k:plan(q.s,q.d,z)for k in modes[1:]})
    bench('load',{k:lambda z=r:q.x.index_select(0,z.s)for k,r in paths.items()},4)
    msg={k:q.x.index_select(0,r.s)*(q.w if k=='raw'else q.w.index_select(0,r.p)) for k,r in paths.items()}
    def write(k):return t.zeros_like(q.x).index_add_(0,paths[k].d,msg[k])
    for k in paths:check(write(k),expect[0])
    bench('write',{k:lambda z=k:write(z)for k in modes},3)
    bench('infer',{k:lambda z=r:apply(q,z)for k,r in paths.items()})
    bench('forward',{k:lambda z=r:apply(g,z,True)for k,r in paths.items()})
    bench('backward',{k:lambda z=u:adj(g,z,True)for k,u in frozen.items()})
    bench('step',{k:lambda z=r:train(g,z,True)for k,r in paths.items()})
    bench('restore',{'raw':lambda:apply(q,v),'restore':lambda:local_restored(q,paths['src']),
                     'local':lambda:local_restored(q,paths['local']),'src':lambda:apply(q,paths['src'])})
    for name,r in paths.items():
        check(train(g,r,True),expect)
        if name!='raw':check(local_restored(q,r),expect[0])
    return result
def main(root,npu,seed,short=False):
    root=Path(root).resolve();root.mkdir()
    dev,wait,meta=setup(npu)
    result=dict(about=meta,cases={},seed=seed)
    tags=list(specs)
    if seed%2==0:tags.reverse()
    if short:tags=['cross']
    for i,k in enumerate(tags):
        a=result['cases'][k]=once(specs[k],dev,wait,seed+10*i,short)
        save(root/(k+'.json'),a)
    save(root/'sweep.json',result)
if __name__=='__main__':main(sys.argv[1],'--npu'in sys.argv,int(sys.argv[2]),'--probe'in sys.argv)
