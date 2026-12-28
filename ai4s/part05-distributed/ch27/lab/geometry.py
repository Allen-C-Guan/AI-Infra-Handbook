"""A fixed read-only geometry. How long can a cache amortize its transfer?"""
from world import *
def indices(step,n,k):
    return (t.arange(k,dtype=t.long)*13+step*16)%n
def make(n,k,c,version,rank):
    base=(t.arange(n,dtype=t.long)*7%257)+rank*300+version*1024
    return (base[:,None]+t.arange(c)).float()
def series(i,n,k,c,changes,dev):
    # Both peers possess the same ordered list of requests and know exactly when values change.
    other=1-i
    ids=[indices(j,n,k) for j in range(len(changes))]
    versions=sorted(set(changes))
    geom={v:make(n,k,c,v,i).to(dev)for v in versions}
    gold=[make(n,k,c,v,other).index_select(0,idx)for v,idx in zip(changes,ids)]
    union=t.cat(ids).unique(sorted=True)
    remap=[t.searchsorted(union,j).to(dev)for j in ids]
    select=[j.to(dev)for j in ids]
    u=union.to(dev)
    def fetch(msg):
        both=msg.new_empty(2*len(msg),c)
        dist.all_gather_into_tensor(both,msg)
        return both.narrow(0,other*len(msg),len(msg)).clone()
    def go(method,stale=False):
        last=None;cached=None;result=[]
        for j,v in enumerate(changes):
            if method=='request':
                y=fetch(geom[v].index_select(0,select[j]))
            else:
                if last is None or (last!=v and not stale):
                    cached=None
                    cached=fetch(geom[v]if method=='full'else geom[v].index_select(0,u))
                    last=v
                y=cached.index_select(0,select[j]if method=='full'else remap[j])
            result.append(y)
        return t.stack(result)
    counts=dict(request=[k,len(ids)],full=[n,len(versions)],subset=[len(u),len(versions)])
    # Include maps in persistent payload. Old local geometry and final output are common.
    keep=dict(request=8*k*len(ids),full=4*n*c+8*k*len(ids),
              subset=4*len(u)*c+8*(len(u)+k*len(ids)))
    return dict(shape=[n,k,c],versions=changes,union=len(u),rows_rounds=counts,
                keep=keep),go,t.stack(gold)
def run(i,n,dev,p,seed,sync):
    assert n==2
    cases={}
    settings=[('tiny',128,[0]*8),('bigger',2048,[0]*8),('change',2048,[0]*4+[1]*4),
              ('always',2048,list(range(8))),('once',2048,[0])]
    for j,(name,rows,version)in enumerate(settings):
        rec,go,gold=series(i,rows,64,16,version,dev)
        jobs={k:lambda k=k:go(k)for k in rec['keep']}
        rec['times']=clocks(jobs,sync,seed+j,reps=13,warm=2)
        rec['memory']=measure(jobs,sync)if dev!='cpu'else{}
        rec['results']={k:equal(f(),gold)for k,f in jobs.items()}
        stale=go('full',True).cpu()
        rec['mistakes']=(stale-gold).abs().amax((1,2)).tolist()
        assert rec['mistakes']==[v*1024 for v in version]
        cases[name]=rec
    return dict(cases=cases)
if __name__=='__main__':trial(run)
