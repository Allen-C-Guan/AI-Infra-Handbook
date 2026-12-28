"""Log our own redispatch path without replacing any PyTorch registration. Forward only."""
import torch,json,sys
from pathlib import Path
from request import batch,serial

def main(out):
    lib=torch.library.Library('six_lab','DEF')
    lib.define('route(Tensor x, Tensor idx, Tensor src) -> Tensor')
    op=torch.ops.six_lab.route.default
    log=[]
    def wrapper(ks,x,i,s):
        if torch.is_grad_enabled():raise RuntimeError('teaching probe is forward only')
        lower=ks & torch._C._after_autograd_keyset
        log.append(dict(step='wrapper',keys=str(ks),next=str(lower)))
        y=op.redispatch(lower,x,i,s)
        log.append(dict(step='back in wrapper'))
        return y
    def standard(ks,x,i,s):
        log.append(dict(step='default implementation',keys=str(ks)))
        return x.index_add(0,i,s)
    def specific(ks,x,i,s):
        log.append(dict(step='specific implementation',keys=str(ks)))
        return x.index_add(0,i,s)
    lib.impl('route',wrapper,'AutogradCPU',with_keyset=True)
    lib.impl('route',standard,'CompositeExplicitAutograd',with_keyset=True)
    x,i,s=batch();want=serial(x,i,s)
    result={}
    for label in ('composite','direct'):
        if label=='direct':lib.impl('route',specific,'CPU',with_keyset=True)
        log.clear()
        tables=[v.replace(str(Path(__file__).resolve()),'keys.py') for v in torch._C._dispatch_dump_table('six_lab::route').splitlines()
                if v.startswith(('CPU:','AutogradCPU:'))]
        with torch.no_grad():y=op(x,i,s)
        assert torch.equal(y,want)
        result[label]=dict(calls=log.copy(),table=tables)
    print(result)
    with out.open('x')as f:json.dump(result,f,indent=1)
if __name__=='__main__':main(Path(sys.argv[1]))
