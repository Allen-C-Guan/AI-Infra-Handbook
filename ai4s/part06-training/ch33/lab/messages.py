"""The same edge counts carry different bytes when feature width changes."""
from plans import *
from world import trial,dist,measure,clocks
def make(count,width,seed):
    # Four directed incoming edges at each destination.
    nodes=count//4
    dst=t.arange(nodes).repeat_interleave(4)
    src=(dst+t.tensor([1,3,7,11]).repeat(nodes))%nodes
    x=t.randint(-5,6,(nodes,width),generator=t.Generator().manual_seed(seed)).float()/16
    return x,src,dst
def join(items,dev):
    offset=0;xs=[];u=[];v=[]
    for x,a,b in items:
        xs.append(x);u.append(a+offset);v.append(b+offset)
        offset+=x.size(0)
    return [t.cat(q,0).to(dev)for q in (xs,u,v)]
def apply(values):
    x,src,dst=values
    msg=x.index_select(0,src)
    return t.zeros_like(x).index_add_(0,dst,msg)
def run(i,n,dev,path,seed,sync):
    factor=2048;budget=10*factor*16*4
    cases={}
    for w in [16,64]:
        data=[make(x*factor,w,seed+j)for j,x in enumerate(edges)]
        oracle=[x[u].reshape(-1,4,w).sum(1)for x,u,v in data]
        for mode in policies:
            p=audit(seed)['graph'][mode]
            groups=p['ranks'][i]
            buf=[join([data[j]for j in q['ids']],dev)for q in groups]
            checks=[]
            for group,tensors in zip(groups,buf):
                y=apply(tensors)
                ref=t.cat([oracle[j] for j in group['ids']])
                assert t.equal(y.cpu(),ref)
                checks.append(dict(ids=group['ids'],value=stamp(y),
                  indices=16*len(tensors[1]),payload=len(tensors[1])*w*4,
                  output=tensors[0].numel()*4))
            assert sum(v['payload'] for v in checks)==p['loads'][i]*factor*w*4
            if mode==policies[0]:jobs={};detail={}
            jobs[mode]=lambda data=buf:[apply(v)for v in data]
            detail[mode]=checks
        ts=clocks(jobs,sync,seed+w,15 if dev!='cpu'else 9,3)
        cases[str(w)]=dict(times=ts,groups=detail,peak=measure(jobs,sync)if dev!='cpu'else {})
    return dict(cases=cases,budget=budget,factor=factor)
if __name__=='__main__':trial(run)
