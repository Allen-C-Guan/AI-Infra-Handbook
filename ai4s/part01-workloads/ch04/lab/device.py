"""Explicitly requested hardware gate, no implicit fallback from a failed test to a different device."""
from pathlib import Path
import json,sys,os
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
import torch
from ops import inputs,add,local,reference,validate

def run(where,f):
    def note(**kv):
        f.write(json.dumps(kv)+'\n');f.flush()
    a,i,s=inputs(torch.float32)
    validate(a,i,s)
    note(device=where,request=[list(t.shape)for t in (a,i,s)],torch=torch.__version__)
    if where=='cpu':
        sync=lambda:None
    else:
        kind,sep,num=where.partition(':')
        if not sep or kind not in ('cuda','npu') or not num.isdigit():raise ValueError(where)
        if kind=='npu':
            import torch_npu
            note(npu=torch_npu.__version__)
        module=getattr(torch,kind);module.set_device(where);sync=module.synchronize
    gold=reference(a,i,s).float()
    for fn in (add,local):
        for dtype in (torch.int64,torch.int32):
            note(test=fn.__name__,index=str(dtype),phase='start')
            x=a.to(where).clone().requires_grad_()
            d=i.to(device=where,dtype=dtype)
            m=s.to(where).clone().requires_grad_()
            y=fn(x,d,m);sync()
            torch.testing.assert_close(y.cpu(),gold)
            torch.testing.assert_close(x.cpu(),a)
            note(phase='forward',passed=True)
            dx,dm=torch.autograd.grad(y.square().sum()*.5,(x,m),create_graph=True)
            sync()
            torch.testing.assert_close(dx.cpu(),gold)
            torch.testing.assert_close(dm.cpu(),gold[i])
            note(phase='first',passed=True)
            hv,=torch.autograd.grad(dm.sum(),m)
            sync()
            torch.testing.assert_close(hv.cpu(),torch.bincount(i)[i,None].expand_as(s).float())
            note(phase='second',passed=True)
if __name__=='__main__':
    with Path(sys.argv[2]).open('x')as f:run(sys.argv[1],f)
