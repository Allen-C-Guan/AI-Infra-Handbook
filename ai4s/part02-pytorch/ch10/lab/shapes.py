"""FakeTensor and export geometry. Unknown data are never guessed."""
import sys,json
from pathlib import Path
import torch as t
from torch._subclasses.fake_tensor import FakeTensorMode
import rows
from testing import sample

@t.library.custom_op('rowbook::nonempty',mutates_args=(),device_types='cpu')
def nonempty(x:t.Tensor,ptr:t.Tensor)->t.Tensor:
    return rows.real(x,ptr)[ptr[1:]!=ptr[:-1]]
@nonempty.register_fake
def fake_filtered(x,ptr):
    rows.metadata(x,ptr)
    n=t.library.get_ctx().new_dynamic_size(min=0)
    return x.new_empty((n,x.shape[1]))

@t.library.custom_op('rowbook::wronglayout',mutates_args=(),device_types='cpu')
def wronglayout(x:t.Tensor,ptr:t.Tensor)->t.Tensor:
    return rows.real(x,ptr)
@wronglayout.register_fake
def fake_wrong(x,ptr):
    rows.metadata(x,ptr)
    return x.new_empty((x.size(1),ptr.numel()-1)).t()
@t.library.custom_op('rowbook::wrongsize',mutates_args=(),device_types='cpu')
def wrongsize(x:t.Tensor,ptr:t.Tensor)->t.Tensor:
    return rows.real(x,ptr)
@wrongsize.register_fake
def fake_short(x,ptr):return x.new_empty((ptr.numel()-2,x.size(1)))

def desc(z):
    return dict(size=list(z.size()),stride=list(z.stride()),dtype=str(z.dtype),
                device=str(z.device),layout=str(z.layout),offset=z.storage_offset())
def check(op,x,p):
    with FakeTensorMode()as mode:
        data=desc(op(mode.from_tensor(x),mode.from_tensor(p)))
    real=desc(op(x,p))
    verdict=t.library.opcheck(op,(x,p),test_utils=('test_faketensor',),
                             raise_exception=False)['test_faketensor']
    return dict(fake=data,actual=real,verdict=str(verdict).splitlines()[0][:235])
class Select(t.nn.Module):
    def __init__(self,compact):
        super().__init__();self.compact=compact
    def forward(self,x,p):
        return nonempty(x,p)if self.compact else rows.correct(x,p)
def main(out):
    t.set_num_threads(1)
    x,p,*_=sample();x=x.detach()
    # Use non-contiguous data with a nonzero offset.
    z=t.empty(3,5,dtype=x.dtype);z[:,1::2]=x;x=z[:,1::2]
    data={k:check(fn,x,p)for k,fn in [('ok',rows.correct),('stride',wronglayout),('size',wrongsize)]}
    ptrs=[p,t.tensor([0,1,2,2,3]),t.tensor([0,0,0,0,3])]
    with FakeTensorMode()as mode:
        u=mode.from_tensor(x)
        bad=mode.from_tensor(ptrs[0])
        try:nonempty(u,bad)
        except Exception as ex:data['without_shape_env']=type(ex).__name__
    data['export']={}
    for compact in [False,True]:
        module=Select(compact)
        ep=t.export.export(module,(x,p),strict=True)
        f=ep.module()
        results=[]
        for ptr in ptrs:
            y=f(x,ptr)
            assert t.equal(y,module(x,ptr))
            results.append(dict(ptr=ptr.tolist(),out=y.tolist(),shape=y.shape))
        data['export'][str(compact)]=dict(code=ep.graph_module.code,
            symbols=str(ep.range_constraints),cases=results)
    # No invalid data go into a kernel. A valid-shaped but invalid offset vector passes metadata.
    bad=t.tensor([0,2,1,3,3])
    with FakeTensorMode()as mode:data['invalid_fake']=desc(rows.correct(mode.from_tensor(x),mode.from_tensor(bad)))
    try:rows.correct(x,bad)
    except ValueError as e:data['invalid_real']=str(e)
    else:raise AssertionError
    with out.open('x')as f:json.dump(data,f,indent=1)
    print([data[k]['verdict']for k in ('ok','stride','size')])
    print(data['export']['True']['symbols'],data.get('without_shape_env'))
if __name__=='__main__':main(Path(sys.argv[1]))
