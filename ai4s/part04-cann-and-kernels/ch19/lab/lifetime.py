"""Charge construction, index generation, dynamic edge weights and restoration to one clock."""
from engine import *
def run(dst,seed,npu,short=False):
    root=Path(dst).resolve();root.mkdir()
    dev,wait,meta=setup(npu)
    n=16384 if npu else 4096
    base=generate(n,37,'mesh')
    emission=t.from_numpy(np.random.default_rng(1919).permutation(n*8)).to(dev)
    src,dst=base.s.to(dev),base.d.to(dev)
    def emit():
        return src.index_select(0,emission),dst.index_select(0,emission)
    hosts=[generate(n,37,'shuffled',v) for v in [0,1]]
    expected=[gold(u,True) for u in hosts]
    check(emit(),hosts[0][:2])
    data=[to(u,dev)for u in hosts];grads=[inputs(u)for u in data]
    out=dict(about=meta,n=n,order=info(emission),topology=[info(src),info(dst)],seed=seed,
        payloads=[[info(x)for x in q]for q in hosts],expected=[[info(x)for x in p]for p in expected],windows={})
    def cost(kind,count,barrier):
        def job(choice):
            train_mode=kind=='step'
            primitive,path=choice.split('/',1)
            mode=path.split('_')[-1];renew=path.startswith('every_')
            def series():
                s,d=emit()
                fixed=None if renew else plan(s,d,mode)
                for i in range(count):
                    q=(grads if train_mode else data)[i%2]
                    r=plan(s,d,mode) if renew else fixed
                    result=train(q,r,True,primitive)if train_mode else apply(q,r,False,primitive)
                    if barrier:wait()
                return result
            return series
        jobs={p+'/'+k:job(p+'/'+k)for p in ('row','view') for k in ('raw','once_src','once_dst','every_src','every_dst')}
        for key,call in jobs.items():
            ans=call();wait()
            truth=expected[(count-1)%2]
            check(ans,truth if kind=='step' else truth[:1])
        return timing(jobs,wait,seed+len(out['windows']),n=3 if short else (23 if npu else 11))
    for kind in ('infer','step'):
        for barrier,count in ([(True,k)for k in ([1,2,3,4,8,16]if npu else[1,4,8])]+[(False,8)]):
            if short and count not in [1,8]:continue
            k=kind+('_sync_'if barrier else '_end_')+str(count)
            z=out['windows'][k]=cost(kind,count,barrier)
            print(k,z['median'],flush=True);save(root/(k+'.json'),z)
    save(root/'lifetime.json',out)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),'--npu'in sys.argv,'--probe'in sys.argv)
