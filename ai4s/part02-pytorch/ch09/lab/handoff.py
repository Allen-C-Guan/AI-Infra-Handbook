"""Executable contracts with explicit target extent. Inputs use separate endpoints."""
import torch as t,json,sys
from torch.fx.experimental.proxy_tensor import make_fx
from pathlib import Path
from edges import inputs,join,check,prepare

def gather(x,i,j,w,base):
    a=x.index_select(0,i)*w
    return base.scatter_add(0,j.expand_as(a),a)
def writable(x,i,j,w,base):
    a=x.index_select(0,i)*w
    return base.clone().scatter_add_(0,j.expand_as(a),a)

class Routed(t.nn.Module):
    def forward(self,x,i,j,w,base):return gather(x,i,j,w,base)

class ByRow(t.nn.Module):
    def forward(self,x,sender,weight,permutation,lengths):
        v=x.index_select(0,sender)*weight.index_select(0,permutation)
        return t.segment_reduce(v,'sum',lengths=lengths)

def contract(q,dtype=t.float32):
    x,i,j,w,g=inputs(q,dtype)
    return x,i,j[:,None],w[:,None],t.zeros_like(g)
def verify(name):
    q=join(name)
    x,i,j,w,base=contract(q)
    g=inputs(q,t.float32)[-1]
    p=prepare(i,j.flatten(),len(x),len(base))
    x.requires_grad_();w.requires_grad_()
    ans={}
    # Row path preserves *every* edge. Do not use the coalesced lengths here.
    samples=[('scatter',Routed(),(x,i,j,w,base)),('row',ByRow(),(x,i[p.perm],w,p.perm,
                                    t.bincount(j.flatten(),minlength=len(g))))]
    for tag,net,args in samples:
        ep=t.export.export(net,args,strict=True)
        y=ep.module()(*args)
        dx,dw=t.autograd.grad(y,(x,w),g)
        truth=check(q,y,dx,dw)
        ans[tag]=dict(ops=[str(n.target)for n in ep.graph.nodes if n.op=='call_function'],
                     code=ep.graph_module.code,result=truth)
    assert not base.any()
    return ans
def main(dest):
    t.set_num_threads(1)
    data={name:verify(name)for name in ('A','B','AB','BA')}
    args=contract(join('B'));fx={}
    for tag,fn in [('write',writable),('pure',t.func.functionalize(writable)),('gather',gather)]:
        gm=make_fx(fn)(*args)
        assert t.equal(gm(*args),gather(*args))
        fx[tag]=dict(ops=[str(n.target)for n in gm.graph.nodes if n.op=='call_function'],code=gm.code)
    info=dict(torch=t.__version__,cases=data,fx=fx)
    with dest.open('x')as f:json.dump(info,f,indent=1)
    print(data['B']['row']['ops'],fx['pure']['ops'])
if __name__=='__main__':main(Path(sys.argv[1]))
