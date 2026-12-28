"""Logical bytes at selected ATen boundaries only. No claim about DRAM transactions."""
import torch as t,sys,json,collections
from pathlib import Path
from torch.utils._python_dispatch import TorchDispatchMode
from plans import example,update,result,compare,run

def bytes_(arg):
    if isinstance(arg,t.Tensor):return arg.numel()*arg.element_size()
    if isinstance(arg,(list,tuple)):return sum(bytes_(v)for v in arg)
    return 0
class Volumes(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.events=[]
    def __torch_dispatch__(self,fn,types,args=(),kwargs=None):
        out=fn(*args,**(kwargs or {}))
        if str(fn) in ('aten.mm.default','aten.addmm.default','aten.tanh.default','aten.tanh_backward.default'):
            self.events.append((str(fn),bytes_(args)+bytes_(list((kwargs or {}).values())),bytes_(out)))
        return out

def main(dest):
    t.set_num_threads(1)
    m,z=example()
    want=run(z,m,'full');data={}
    for k in ('full','immediate','deferred','model','region','checkpoint_blocks','reencode'):
        m,z=example()
        with Volumes()as v:loss=update(m,z,k)
        assert compare(result(m,loss),want)['accepted']
        ops={}
        for op in sorted(set(tag for tag,_,_ in v.events)):
            events=[x for x in v.events if x[0]==op]
            ops[op]=dict(calls=len(events),read=sum(x[1] for x in events),write=sum(x[2] for x in events))
        data[k]=dict(ops=ops,logical=sum(u+v for _,u,v in v.events))
    with dest.open('x')as f:json.dump(data,f,indent=1)
    print([(k,q['logical'])for k,q in data.items()])
if __name__=='__main__':main(Path(sys.argv[1]))
