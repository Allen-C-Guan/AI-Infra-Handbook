"""Optional correctness gate. Specify the accelerator explicitly. Does not run by default.
Place this file in the lab directory and run with an allocated device on a compatible host.
Thresholds demonstrate interface checks only. They do not certify production science accuracy."""
import argparse,json,sys,contextlib
from pathlib import Path
import torch as t
from workload import inputs,trace_request
from compare import path

def trial(device):
    kind=device.split(':')[0]
    if kind=='npu':
        import torch_npu
        t.npu.set_device(device)
        sync=lambda:t.npu.synchronize()
    elif kind=='cuda':
        t.cuda.set_device(device)
        sync=lambda:t.cuda.synchronize()
    elif device=='cpu':
        sync=lambda:None
    else:raise ValueError(device)
    m,z=inputs()
    ref_loss,ref_grad,_=trace_request(m,z)
    m.to(device=device,dtype=t.float32);z=z.to(device=device,dtype=t.float32)
    # Expose a single overload separately from the entire request.
    a=t.full((32,768),2.,device=device,dtype=t.float32,requires_grad=True)
    y=t.full_like(a,.5,requires_grad=True)
    op=t.ops.aten.tanh_backward.default(a,y)
    ga,gy=t.autograd.grad(op,(a,y),t.full_like(a,3.))
    sync()
    for u,v in [(op,1.5),(ga,2.25),(gy,-6.)]:
        t.testing.assert_close(u.cpu(),t.full_like(u.cpu(),v),rtol=1e-5,atol=1e-6)
    result=dict(device=device,torch=t.__version__,grad_input_dtype='float32',trials={})
    if kind=='npu':result['torch_npu']=torch_npu.__version__
    for k in ['eager','immediate','separate','packed']:
        if k=='immediate':f,g,_=trace_request(m,z,policy=k)
        else:f,g,_=path(m,z,k)
        sync()
        f,g=f.cpu().double(),g.cpu().double()
        result['trials'][k]=dict(loss_abs=float(abs(f-ref_loss)),max_grad_abs=float(abs(g-ref_grad).max()))
        t.testing.assert_close(f,ref_loss,rtol=2e-4,atol=2e-5)
        t.testing.assert_close(g,ref_grad,rtol=2e-4,atol=2e-5)
    return result
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    args.out.write_text(json.dumps(trial(args.device),indent=2));print('checked',args.device)
