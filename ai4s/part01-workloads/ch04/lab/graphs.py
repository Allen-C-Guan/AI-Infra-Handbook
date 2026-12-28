"""Capture boundaries are explicit. No claim about a device compiler."""
import json,sys
from pathlib import Path
import torch
from torch.fx.experimental.proxy_tensor import make_fx
from ops import inputs,local,owned,reference

def nodes(gm):
    return [dict(kind=n.op,target=str(n.target))for n in gm.graph.nodes if n.op.startswith('call_')]
def main(path):
    torch.set_num_threads(1)
    x,i,m=inputs(torch.float32)
    gold=reference(x,i,m).float()
    got={}
    for name,fn in [('local',local),('external',owned)]:
        for kind,use in [('raw',fn),('functional',torch.func.functionalize(fn))]:
            g=make_fx(use)(x.clone(),i,m)
            base=x.clone()
            y=g(base,i,m)
            assert torch.equal(y,gold)
            if name=='external':assert torch.equal(base,gold)
            else:assert torch.equal(base,x)
            got[name+'_'+kind]=dict(calls=nodes(g),mutated=not torch.equal(base,x),
                                    returned_same_storage=base.data_ptr()==y.data_ptr())
    seen=[]
    def backend(gm,example_inputs):
        seen.append(nodes(gm))
        return gm.forward
    compiled=torch.compile(local,backend=backend,fullgraph=True)
    for index in (i,torch.tensor([0,2,2,2,0])):
        y=compiled(x,index,m)
        assert torch.equal(y,reference(x,index,m).float())
    # CPU AOT eager runs both the forward and the first derivative.
    def loss(a,i,z):return local(a,i,z).square().sum()*.5
    a=x.clone().requires_grad_();z=m.clone().requires_grad_()
    result=torch.compile(loss,backend='aot_eager',fullgraph=True)(a,i,z)
    da,ds=torch.autograd.grad(result,(a,z))
    assert torch.equal(da,gold) and torch.equal(ds,gold[i])
    out=dict(torch=torch.__version__,fx=got,dynamo=seen,aot=dict(loss=float(result.detach()),ds=ds.tolist()))
    with path.open('x')as f:json.dump(out,f,indent=2)
    print(out)
if __name__=='__main__':main(Path(sys.argv[1]))
