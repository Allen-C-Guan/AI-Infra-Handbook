"""On equal partitions, can we do one fewer set of copies? Keep the exchange primitive fixed."""
from operator30 import *
class Regular:
    def __init__(self,hop):
        self.m=hop
        self.u,self.v=hop.p['split']+1,hop.p['join']+1
        self.count=len(hop.p['group'])
        assert len(set(hop.p['cuts']))==1 and len(set(hop.p['parts']))==1
    def pack(self,x):
        return x.unflatten(self.u,(self.count,-1)).movedim(self.u,0).contiguous().view(-1)
    def unpack(self,v):
        shape=(self.count,*self.m.shapes[0])
        return v.view(shape).movedim(0,self.v).flatten(self.v,self.v+1)
    def __call__(self,x):
        assert not x.requires_grad
        z=send(self.pack(x),self.m.group,*self.m.sizes,self.m.pad)
        return self.unpack(z)
    def describe(self):return self.m.describe()

def tune(block):
    for label in ('p','q','pr','qr'):
        setattr(block.p,label,Regular(getattr(block.p,label)))
    return block

def run(i,n,dev,p,seed,sync):
    team=Teams(i)
    cases={}
    for shape in ((16,24,30),(32,48,126),(64,96,126)):
        vals=problem(shape,seed)
        ref=truth(vals,8,False)
        models={}
        for k in ('pencil','pad'):
            models[k]=Block(team,vals,8,k,dev)
            models[k+'_packed']=tune(Block(team,vals,8,k,dev))
        ts=clocks(models,sync,seed+shape[0],19 if dev!='cpu'else 9,4)
        checks={k:v.audit(v(),ref)for k,v in models.items()}
        cases['x'.join(map(str,shape))]=dict(times=ts,checks=checks,shape=shape,
            peak=measure(models,sync)if dev!='cpu'else {},itineraries={k:v.route()for k,v in models.items()})
    return dict(cases=cases)
if __name__=='__main__':trial(run)
