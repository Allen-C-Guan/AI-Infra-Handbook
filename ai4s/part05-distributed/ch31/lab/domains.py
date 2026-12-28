"""Compare physical bindings without changing any logical source or destination."""
from letters import *

class Pairs:
    def __init__(self,i):
        self.i=i
        self.groups={}
        for pair in ([0,1],[2,3],[0,2],[1,3],[0,3],[1,2]):
            group=dist.new_group(pair)
            if i in pair:self.groups[sum(pair)-i]=group
        assert len(self.groups)==3
    def program(self,place,c,method,dev):
        i=self.i
        me=place.index(i)
        peer=place[me^1]
        # Logical partners 0/1 and 2/3. Each asks for half of the other's table.
        x=(t.arange(c)%7).float()[None,:]+t.arange(16).float()[:,None]*8+1000*me
        x=x.to(dev)
        group=self.groups[peer]
        assert dist.get_rank(group)==(0 if i<peer else 1)
        # Each pair maps the smaller logical id to the smaller global rank.
        assert (me%2)==dist.get_rank(group)
        s=[8 if q in (i,peer)else 0 for q in range(4)]
        def run():
            if method=='pair':
                y=t.empty_like(x)
                dist.all_to_all_single(y,x,group=group)
                return y
            if method=='world':
                y=t.empty_like(x)
                dist.all_to_all_single(y,x,s,s)
                return y
            if method=='neighbor':
                take=x.chunk(2)
                y=t.empty_like(take[0])
                msg=[dist.P2POp(dist.isend,take[1-me%2],peer),dist.P2POp(dist.irecv,y,peer)]
                for w in dist.batch_isend_irecv(msg):w.wait()
                return t.cat((y,take[1])if me%2 else (take[0],y))
            raise KeyError(method)
        return run

def expected(me,c):
    rows=t.arange(8)+8*(me%2)
    first=me-me%2
    return t.cat([1000*(first+j)+8*rows[:,None].float()+(t.arange(c)%7).float()[None,:]for j in [0,1]])

def run(i,n,dev,p,seed,sync):
    domain=Pairs(i)
    cases={}
    dist.barrier()
    for c in (1024,65536):
        jobs={};mapping={}
        for name,order in [('same',[0,1,2,3]),('cross',[0,2,1,3]),('other',[0,3,1,2])]:
            # The name describes host affinity only, not a measurement of path length.
            me=order.index(i)
            mapping[name]=[me,order[me^1]]
            for k in ('pair','world','neighbor'):
                jobs[name+'/'+k]=domain.program(order,c,k,dev)
        ts=clocks(jobs,sync,seed+c,19 if dev!='cpu'else 7,4)
        checks={k:equal(f(),expected(mapping[k.split('/')[0]][0],c))for k,f in jobs.items()}
        cases[str(c)]=dict(times=ts,map=mapping,checks=checks,peak=measure(jobs,sync)if dev!='cpu'else {})
    return dict(cases=cases)
if __name__=='__main__':trial(run)
