"""Geometry, layout, aliases, pointer ownership. Bad inputs stop at a checked boundary."""
from pathlib import Path
import json,sys,torch as t
import rows
from oracle import suite,small
from testing import sample

def failure(fn):
    try:fn()
    except (ValueError,RuntimeError,TypeError,IndexError,AssertionError)as err:
        return dict(type=type(err).__name__,reason=str(err).replace(sys.prefix,'<env>').splitlines()[0][:240])
    raise AssertionError('accepted invalid sample')

def valid_set(fn):
    cases=[]
    for d in suite():
        for dtype in (t.float32,t.float64):
            for strided in (False,True):
                width=d['c'];e=len(d['x']);m=len(d['ptr'])-1
                def array(key,n):return t.tensor(d[key],dtype=dtype).reshape(n,width)
                x=array('x',e);p=t.tensor(d['ptr'],dtype=t.long)
                if strided:
                    buf=t.full((e,2*width+1),99.,dtype=dtype)
                    buf[:,1::2]=x;x=buf[:,1::2]
                    pad=t.full((2*len(p),),-77,dtype=t.long)
                    pad[1::2]=p;p=pad[1::2]
                versions=(x._version,p._version)
                x.requires_grad_()
                y=fn(x,p)
                assert y.is_contiguous() and y.storage_offset()==0
                assert not t._C._is_alias_of(y,x)and not t._C._is_alias_of(y,p)
                assert t.equal(y,array('y',m))
                gx,=t.autograd.grad(y,x,array('upstream',m))
                assert t.equal(gx,array('dx',e))
                assert (x._version,p._version)==versions
                assert t.equal(x,array('x',e)) and p.tolist()==d['ptr']
                cases.append(dict(case=d['name'],dtype=str(dtype),stride=x.stride(),
                              offset=x.storage_offset(),pstride=p.stride(),out=y.shape,layout=y.stride()))
    return cases

def invalid_set(fn):
    x,p,g,v=sample()
    bad={
      'no_ptr':(x,p[:0]),'short':(x,t.tensor([0,1,2])),'nonzero':(x,t.tensor([1,2,3])),
      'backward':(x,t.tensor([0,2,1,3])),'negative':(x,t.tensor([0,-1,3])),
      'wrap':(x,t.tensor([0,2**32+1,3])),'minmax':(x,t.tensor([0,-2**63,2**63-1,3])),
      'ptype':(x,p.int()),'dtype':(x.half(),p),'rank':(x,p[None]),
      'values':(x[:,0],p),'channels':(x[:,:0],p),'norows':(x,t.tensor([0]))}
    failures={k:failure(lambda:fn(a,b)) for k,(a,b)in bad.items()}
    assert bad['wrap'][1].int().tolist()==[0,1,3]
    return failures

@t.library.custom_op('rowbook::alias',mutates_args=(),device_types='cpu')
def alias(x:t.Tensor,ptr:t.Tensor)->t.Tensor:
    rows.checked(x,ptr)
    if x.size(0)==1 and ptr.numel()==2:return x
    return rows.native(x,ptr)
alias.register_fake(rows.fake)

def main(out):
    t.set_num_threads(1)
    report=valid_set(rows.correct)
    bad=invalid_set(rows.correct)
    x,p,g,v=sample()
    y=rows.correct(x,p);p.view(-1)[1]=1
    version=failure(lambda:t.autograd.grad(y,x,g))
    a=t.tensor([[7.]]);q=t.tensor([0,1])
    alias_error=failure(lambda:alias(a,q))
    y=rows.correct(a,q);y.add_(6)
    assert a.item()==7 and y.item()==13
    # Different device metadata is rejected even before reading offsets.
    mixed=failure(lambda:rows.checked(x,t.empty(5,dtype=t.long,device='meta')))
    with out.open('x')as f:json.dump(dict(accepted=report,rejected=bad,mixed=mixed,
             alias=alias_error,stale=version),f,indent=1)
    print(len(report),list(bad),version['type'],alias_error['type'])
if __name__=='__main__':main(Path(sys.argv[1]))
