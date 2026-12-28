"""One program, three boundaries. Count FX graphs *submitted* to the backend."""
import sys,json
from pathlib import Path
from dataclasses import dataclass
import torch
from batch import *

@dataclass
class Request:
    tag:str
    units:str
    x:torch.Tensor
    valid:torch.Tensor
    edge:torch.Tensor
    blank:torch.Tensor

def direct(x,mask,ij,blank,factor):
    return reduce_values(x*factor,mask,ij,blank)

def branched(r):
    if r.units=='m/s':x=r.x
    elif r.units=='cm/s':x=r.x*0.01
    else:raise ValueError('bad unit')
    return reduce_values(x,r.valid,r.edge,r.blank)

def host(r):
    # Deliberately lift this decision outside Dynamo. No conversion is implicit.
    coeff={'m/s':1.0,'cm/s':0.01}[r.units]
    return r.x,r.valid,r.edge,r.blank,r.x.new_tensor(coeff)

class Consumer(torch.nn.Module):
    def forward(self,r):
        return branched(r)

def trace(fn,args,gold):
    torch.compiler.reset()
    graphs=[]
    def backend(gm,example_inputs):
        graphs.append(dict(code=gm.code,n_inputs=len(example_inputs)))
        return gm.forward
    call=torch.compile(fn,backend=backend,fullgraph=True,dynamic=False)
    seen=[]
    for arg,want in zip(args,gold):
        got=call(*arg)
        torch.testing.assert_close(got,want)
        seen.append(len(graphs))
    return dict(after=seen,graphs=graphs)

def main(out):
    torch.set_num_threads(1)
    a,b=samples()
    p=pack((a,b));rev=pack((b,a))
    u=Request('s0','m/s',*p.tensors())
    seq=[u,replace(u,tag='s1'),replace(u,units='cm/s',x=u.x*100),
         Request('s2','m/s',*rev.tensors())]
    gold=[run(q)for q in (p,p,p,rev)]
    branch=trace(branched,[(r,) for r in seq],gold)
    plain=trace(direct,[host(r)for r in seq],gold)
    bad=deliver(p,*gold[-1])
    assert bad!=deliver(rev,*gold[-1])
    # Compare the mixed record (including strings) with a tensor-only signature.
    torch.compiler.reset()
    model=Consumer()
    try:torch.export.export(model,(u,),strict=False)
    except Exception as e:before=[type(e).__name__,str(e).splitlines()[0]]
    else:before=['accepted']
    torch.export.register_dataclass(Request)
    exported=torch.export.export(model,(u,),strict=False)
    mod=exported.module()
    torch.testing.assert_close(mod(u),gold[0])
    try:mod(seq[2])
    except Exception as e:changed=[type(e).__name__,str(e).splitlines()[0]]
    else:changed=['accepted']
    class Explicit(torch.nn.Module):
        def forward(self,x,mask,ij,blank,factor):
            return direct(x,mask,ij,blank,factor)
    flat=torch.export.export(Explicit(),host(u),strict=False).module()
    for r,t in zip(seq,gold):torch.testing.assert_close(flat(*host(r)),t)
    info=dict(torch=torch.__version__,branch=branch,plain=plain,stale=bad,
              export=dict(before=before,signature=str(exported.graph_signature),
                          different_units=changed,explicit_passed=len(seq)))
    with out.open('x')as f:json.dump(info,f,indent=1)
    print(branch['after'],plain['after'],before,changed)
if __name__=='__main__':main(Path(sys.argv[1]))
