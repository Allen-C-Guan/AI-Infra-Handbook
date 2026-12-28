"""Run DeepXDE's two public PyTorch classes and select the same ordered outputs."""
import os
os.environ['DDE_BACKEND']='pytorch'
from query import *
import deepxde as dde
from torch import nn
def test(ctor,case):
    cfg,xs,g,ref=case
    x,y,A,B,c,i,j=ready(xs,False)
    x.requires_grad_();y.requires_grad_()
    t.manual_seed(317)
    branch=nn.Sequential(nn.Linear(9,32,bias=False),nn.Tanh())
    net=ctor([9,branch],[2,32],'tanh','Glorot normal')
    b=net.trunk.linears[0]
    with t.no_grad():
        branch[0].weight.copy_(A.T)
        b.weight.copy_(B.T)
        b.bias.zero_();b.bias.requires_grad_(False)
        net.b[0].copy_(c)
    def f(x,y,i,j):
        if ctor is dde.nn.DeepONet:
            v=net((x.index_select(0,i),y.index_select(0,j)))
            return v[:,0],v
        v=net((x,y))
        return v.flatten().index_select(0,i*y.shape[0]+j),v
    def call(fn):
        z,out=fn(x,y,i,j)
        dx,dy,dA,dB,dc=t.autograd.grad(z,(x,y,branch[0].weight,b.weight,net.b[0]),g)
        return dict(raw=list(out.shape),returned=brief(z),errors=compare((z,dx,dy,dA.T,dB.T,dc),ref))
    eager=call(f)
    captured=[]
    def record(graph,values):
        captured.append(signature(graph));return graph
    t._dynamo.reset()
    observed=call(t.compile(f,fullgraph=True,dynamic=False,backend=record))
    assert eager==observed and len(captured)==1
    return dict(eager=eager,graph=captured[0])
def run(dest):
    bind()
    root=Path(dde.__file__).parent
    paths=['nn/pytorch/deeponet.py','nn/pytorch/fnn.py','nn/deeponet_strategy.py']
    r=dict(version=dde.__version__,sources={k:digest((root/k).read_bytes())for k in paths},cases={})
    for typ in (dde.nn.DeepONet,dde.nn.DeepONetCartesianProd):
        item=r['cases'][typ.__name__]=test(typ,shape_case(8,128,256))
        print(typ.__name__,item['eager']['raw'],item['eager']['errors'])
    save(dest,r)
if __name__=='__main__':run(sys.argv[1])
