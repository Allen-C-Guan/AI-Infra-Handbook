"""One-device, explicit FP32 trace. Separates numerical verification from the measured scope."""
from pathlib import Path
import sys,json,torch as t
from handoff import gather,contract,ByRow
from edges import check,join,prepare
def main(spec,folder):
    ext=None
    if spec.startswith('npu:'):
        import torch_npu
        ext=torch_npu.__version__
        import torch_npu.profiler as prof
    else:import torch.profiler as prof
    dev=t.device(spec)
    if dev.type not in ('npu','cuda','cpu'):raise ValueError('use an assigned device')
    unit=None if dev.type=='cpu'else getattr(t,dev.type)
    if unit:
        if dev.index is None:raise ValueError('assign a device')
        unit.set_device(dev)
    def sync():
        if unit:unit.synchronize()
    folder.mkdir()
    def log(**d):
        with (folder/'steps.jsonl').open('a')as f:print(json.dumps(d),file=f)
    log(device=spec,stream=str(unit.current_stream())if unit else None,torch=t.__version__,ext=ext)
    opts={'record_shapes':True,'activities':[prof.ProfilerActivity.CPU]}
    if unit:opts['activities'].append(getattr(prof.ProfilerActivity,dev.type.upper()))
    if ext:opts['on_trace_ready']=prof.tensorboard_trace_handler(str(folder.resolve()))
    q=join('B')
    host=contract(q);p=prepare(host[1],host[2].flatten(),3,5)
    x,i,j,w,base=[v.to(dev)for v in host]
    g=t.tensor(q['g'],device=dev,dtype=x.dtype)
    x.requires_grad_();w.requires_grad_()
    send=host[1][p.perm].to(dev);order=p.perm.to(dev)
    lengths=t.bincount(host[2].flatten(),minlength=5).to(dev)
    sync()
    with prof.profile(**opts)as ctx:
        for name,fn in [('gather',lambda:gather(x,i,j,w,base)),
                        ('row',lambda:ByRow()(x,send,w,order,lengths))]:
            log(method=name,start=True,inputs=[(list(v.shape),v.stride(),str(v.dtype))for v in (x,i,j,w,base,send,order,lengths)])
            with t.profiler.record_function('nine/'+name+'/forward'):
                y=fn();sync()
            with t.profiler.record_function('nine/'+name+'/backward'):
                dx,dw=t.autograd.grad(y,(x,w),g);sync()
            with t.profiler.record_function('check/'+name):
                result=check(q,y.cpu(),dx.cpu(),dw.cpu())
                log(method=name,result=result)
    if not ext:ctx.export_chrome_trace(str(folder/'trace.json'))
if __name__=='__main__':main(sys.argv[1],Path(sys.argv[2]))
