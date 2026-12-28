"""A native E x 2 edge list. Include the conversion that makes the row identifiers contiguous."""
from engine import *
def main(dst,seed):
    root=Path(dst).resolve();root.mkdir()
    dev,wait,meta=setup(True)
    host=generate(16384,37,'shuffled')
    ref=gold(host);data=to(host,dev)
    pairs=t.stack((data.s,data.d),dim=1)
    src,dst=pairs[:,0],pairs[:,1]
    assert src.stride()==dst.stride()==(2,)
    compact=(src.contiguous(),dst.contiguous())
    def make(key,kind):
        q=inputs(data)if kind=='train' else data
        def work():
            if key=='once':s,d=compact
            elif key=='each':s,d=src.contiguous(),dst.contiguous()
            elif key=='mixed':s,d=compact
            else:s,d=src,dst
            f=q.x.size(1)
            if key in ('row','mixed'):u=q.x.index_select(0,s)
            else:u=q.x.gather(0,s[:,None].expand(-1,f))
            m=u*q.w
            b=t.zeros_like(q.x)
            if key=='row':y=b.index_add_(0,d,m)
            else:y=b.scatter_add_(0,d[:,None].expand_as(m),m)
            return (y,m,*adj(q,(y,m)))if kind=='train' else y
        return work
    def both():return src.contiguous(),dst.contiguous()
    record=dict(about=meta,pairs=info(pairs),results=[info(u)for u in ref],windows={})
    comp=timing({'copy':both},wait,seed,31)
    record['copy']=comp
    calls={}
    for i,kind in enumerate(('infer','train')):
        jobs={k:make(k,kind) for k in ('row','view','each','once','mixed')}
        for k,fn in jobs.items():
            check(fn(),ref if i else ref[0]);calls[kind+'_'+k]=fn
        rec=record['windows'][kind]=timing(jobs,wait,seed+i+1,41)
        print('COLUMNS',kind,rec['median'],comp['median'],flush=True)
    record['profile']=profile(calls,root/'raw',n=5,seed=seed)
    save(root/'columns.json',record)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
