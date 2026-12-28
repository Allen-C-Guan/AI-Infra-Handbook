"""Measure amortization and falsify reuse by changing one source column in one group."""
from ascend import *

class Versioned:
    """One operator, one caller, one stream. An immutable version is a producer guarantee."""
    def __init__(self):self.key=None;self.value=None;self.misses=0
    def plan(self,a,version):
        key=(version,tuple(a.keep.shape),a.q.size(2),a.q.device)
        if version is None or self.key!=key:
            self.value=prep(a.keep,a.q.size(2))
            self.key=key;self.misses+=1
        return self.value

def call(a,plan,goal):
    return run(lambda q,k,v,b,g:join(q,k,v,b,g,plan,32),a,goal)

def main(root,dev,wait,seed):
    assert dev!='cpu'
    a=example(96,4,96,96,32,'empty',seed=71).on(dev,t.float32)
    keep=a.keep.clone();keep[0,:,:,0:2]=keep[0,:,:,0:2].flip(-1)
    b=a._replace(keep=keep)
    assert t.equal(b.keep.sum(-1),a.keep.sum(-1))
    ref=reference(b)
    ctrl=Versioned()
    old=ctrl.plan(a,'v1')
    # Deliberately wrong producer tag. The mask used by forward is stale;
    # a bias reconstruction based on the new keep table would also be inconsistent.
    stale=call(b,ctrl.plan(b,'v1'),'train')
    fault=[diff(x,y,None)for x,y in zip(stale,ref[:4])]
    assert fault[0][0]>.01
    repaired=check(call(b,ctrl.plan(b,'v2'),'learn'),ref,.0001)
    assert ctrl.misses==2
    rows={}
    pool=[example(96,4,96,96,32,'empty',seed=316+i).on(dev,t.float32)for i in range(4)]
    assert all(t.equal(u.keep,a.keep)for u in pool)
    for u in pool:check(call(u,old,'train'),reference(u)[:4],.0001)
    for k in (1,2,4):
        def series(which):
            fresh=Versioned()
            for i,u in enumerate(pool):
                if which=='sdpa':out=run(sdpa,u,'train')
                else:out=call(u,fresh.plan(u,i//k if which=='reuse'else None),'train')
                del out
            if which!='sdpa':assert fresh.misses==(4//k if which=='reuse'else 4)
        jobs={name:lambda name=name:series(name)for name in ('sdpa','reuse','rebuild')}
        tm=timing(jobs,wait,seed+k,21)
        print('lease',k,tm['median'],flush=True)
        rows[k]=tm
    return dict(versions=[info(a.keep),info(keep)],same_count=True,fault=fault,
                corrected=repaired,cycles=rows,inputs=[v.describe()for v in pool])
if __name__=='__main__':serial(main)
