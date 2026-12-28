"""Reusing a value does not permit dropping a derivative. Run under two ranks."""
from world import *
from wire import Borrow,records
from strip import initial

def points(name):
    coords=[2*i for i in range(10)]
    if name=='move':coords[5],coords[7]=coords[7],coords[5]
    if name=='empty':coords[5:]=[v+10 for v in coords[5:]]
    if name=='uneven':coords[5:]=[10,11,12,16,19]
    return coords

def plan(coords,cut=5):
    own=[list(range(cut)),list(range(cut,10))]
    def edges(targets):
        return [(i,j) for j in targets for i,z in enumerate(coords)if i!=j and abs(z-coords[j])<=4]
    pairs=list(map(edges,own))
    read=[sorted({i for i,_ in es if i not in ids})for ids,es in zip(own,pairs)]
    plans=[]
    for r,ids in enumerate(own):
        src=ids+read[r]
        send=read[1-r]
        plans.append(dict(own=ids,read=read[r],send=send,pack=[ids.index(i)for i in send],
            edges=pairs[r],src=[src.index(i) for i,j in pairs[r]],dst=[ids.index(j)for i,j in pairs[r]]))
    return plans

def dense(coords):
    a=t.tensor(coords)
    adj=((a[:,None]-a[None,:]).abs()<=4).float()
    return t.eye(len(a))+(adj-t.diag(adj.sum(1)))/8

def field():
    x=t.tensor(initial(),dtype=t.float32)
    x[5:]=t.tensor([16,32,48,24,12])
    return x,t.tensor([1,2,3,7,11,13,17,19,23,29.])

def query(coords,r,dev,cut=5,omit=-1,stale=False):
    a=dense(coords)
    x,g=field()
    z=x.clone().requires_grad_()
    full=a@z
    oracle=t.autograd.grad(full,z,g)[0]
    assert t.equal(oracle,a.T@g)
    p=plan(coords,cut)[r]
    val=x[p['own']].to(dev).requires_grad_()
    plan_used=plan(points('base'),cut)[r] if stale else p
    idx=lambda seq:t.tensor(seq,dtype=t.int64,device=dev)
    log=[]
    halo=None
    if p['read']:
        packet=val.index_select(0,idx(plan_used['pack']))
        halo=Borrow.apply(packet,len(p['read']),r,'pair',log,omit)
        all_rows=t.cat((val,halo))
    else:all_rows=val
    dst=idx(p['dst'])
    delta=all_rows.index_select(0,idx(p['src']))-val.index_select(0,dst)
    y=val.index_add(0,dst,delta/8)
    dx=t.autograd.grad(y,val,g[p['own']].to(dev))[0]
    ys=[v.detach().cpu()for v in (y,dx)]
    refs=[v.detach()[p['own']] for v in (full,oracle)]
    gaps=[float((u-v).abs().max())for u,v in zip(ys,refs)]
    if not stale:assert gaps[0]==0
    if omit==-1 and not stale:assert gaps[1]==0
    return dict(coords=coords,plan=p,used=plan_used['send'],wire=records(log),gaps=gaps,
        local=[v.tolist()for v in ys],ref=[v.tolist()for v in refs])

def run(i,n,dev,p,seed,sync):
    v={name:query(points(name),i,dev)for name in ('base','move','empty','uneven')}
    v.update(missing=query(points('base'),i,dev,omit=0),wrong=query(points('move'),i,dev,stale=True))
    for k in (1,4,7,9):v['cut'+str(k)]=query(points('base'),i,dev,k)
    assert v['missing']['gaps']==[0.,2.25 if i else 0.]
    if i==0:assert v['wrong']['gaps'][0]>0
    return dict(cases=v)
if __name__=='__main__':trial(run)
