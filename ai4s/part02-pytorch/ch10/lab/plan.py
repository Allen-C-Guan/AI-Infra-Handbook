"""Host ingest owns a snapshot. Only previously validated row IDs enter compiled regions."""
import torch as t,json,sys
from pathlib import Path
import rows
from testing import sample
from bounds import failure
from oracle import validate

class Plan:
    def __init__(self,x,ptr,revision):
        rows.metadata(x,ptr)
        local=ptr.detach().clone(memory_format=t.contiguous_format)
        self.__count=x.size(0)
        validate(local.tolist(),self.__count)
        self.__revision=revision
        self.__rows=local.numel()-1
        self.__ids=rows.owners(local,self.__count)
        self.__version=self.__ids._version

    def ids(self):return self.__ids.clone()
    def apply(self,x,revision,runner=rows.from_ids):
        if revision!=self.__revision:raise ValueError('topology revision')
        if x.ndim!=2 or x.size(0)!=self.__count:raise ValueError('edge count')
        if x.layout!=t.strided or x.device.type!='cpu' or x.dtype not in (t.float32,t.float64) or x.size(1)<1:
            raise ValueError('values')
        if self.__ids._version!=self.__version:raise RuntimeError('mutated indices')
        # runner must be trusted to read the private tensor synchronously without mutating it.
        return runner(x,self.__ids,self.__rows)

class Exported(t.nn.Module):
    def forward(self,x,p):return rows.correct(x,p)

def main(out):
    t.set_num_threads(1)
    x,p,g,v=sample()
    def checks():
        runner=t.compile(rows.from_ids,backend='aot_eager',fullgraph=True)
        a=Plan(x,p,'r1')
        old=a.apply(x,'r1',runner)
        dx,=t.autograd.grad(old,x,g)
        p[2]=2  # New valid relation, same dimensions.
        b=Plan(x,p,'r2')
        stale=a.apply(x,'r1')
        fresh=b.apply(x,'r2',runner)
        expected=rows.correct(x,p)
        assert t.equal(old,stale) and t.equal(expected,fresh)and not t.equal(old,fresh)
        ids=a.ids();ids.zero_()
        assert t.equal(a.apply(x,'r1'),old)
        refuse=failure(lambda:a.apply(x,'r2'))
        # Cases with invalid bounds never reach a numerical consumer.
        reached=[]
        def sentinel(*args):reached.append(1)
        invalid=failure(lambda:Plan(x,p+1,'bad').apply(x,'bad',sentinel))
        assert not reached
        # Test the contract with a dishonest consumer only in an isolated temporary plan.
        test=Plan(x,p,'other')
        test.apply(x,'other',lambda data,idx,r:idx.add_(0))
        change=failure(lambda:test.apply(x,'other'))
        return dict(old=old.tolist(),old_ids=a.ids().tolist(),dx=dx.tolist(),fresh=fresh.tolist(),
                    new_ids=b.ids().tolist(),refuse=refuse,invalid=invalid,called=reached,mutation=change)
    info=checks()
    x,p,*_=sample()
    export=t.export.export(Exported(),(x,p),strict=True).module()
    # Same invalid request, different first diagnosis: static shape guard vs endpoint validation.
    bad=t.tensor([1,1,2,2,3,4])
    info['eager']=failure(lambda:rows.correct(x,bad))
    info['export']=failure(lambda:export(x,bad))
    info['same_shape']=failure(lambda:export(x,p+1))
    with out.open('x')as f:json.dump(info,f,indent=1)
    print(info['eager'],info['export'],info['same_shape'])
if __name__=='__main__':main(Path(sys.argv[1]))
