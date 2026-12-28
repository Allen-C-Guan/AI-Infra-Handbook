"""Exercise public PyG scatter and distinguish sizes from data."""
from sample import *
from torch_geometric.utils import scatter
import torch_geometric as pyg
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from capture import record,describe
from front import compressed_wrong,compact,declared
def minimal(x,i,p):return scatter(x,i,dim=0,reduce='sum')
def complete(x,i,p):return scatter(x,i,dim=0,dim_size=p.size(0)-1,reduce='sum')
def fake(args):
    x,i,p=args
    mode=FakeTensorMode(shape_env=ShapeEnv(allow_scalar_outputs=True))
    with mode:
        z=mode.from_tensor(i,static_shapes=True)
        hi=z.max()
        number=hi.item()
        result=metadata(hi)
        sym=metadata(number)
        try:bool(number+1>4)
        except Exception as e:reason=describe(e)['type']
        else:reason='resolved'
    return dict(index=metadata(z),scalar=result,unbacked=sym,comparison=reason)
def main(out):
    path=Path(pyg.__file__).parent/'utils/_scatter.py'
    data=dict(version=pyg.__version__,sha=digest(path),cases={})
    for key in VALID:
        x,i,p=batch(key)
        y=oracle(x,i,p)
        a=minimal(x,i,p);b=complete(x,i,p)
        assert b.tolist()==y
        assert a.tolist()==y[:max(i.tolist(),default=-1)+1]
        keep,z=compact(x,i,p)
        data['cases'][key]=dict(minimal=a.tolist(),complete=b.tolist(),shape=list(a.shape),
            compact=[keep.tolist(),z.tolist()],wrong=compressed_wrong(x,i,p).tolist())
    data['fake']=[fake(batch(key)) for key in ('tail','last')]
    for fn in (minimal,complete):
        data[fn.__name__]=[record(fn,['tail','last','tail'],full=k)for k in (False,True)]
    write(out,data)
if __name__=='__main__':main(sys.argv[1])
