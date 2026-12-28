"""Optional one-device capture. No implicit device selection. Writes to a new directory."""
import os,sys,json
from pathlib import Path
import torch
from request import batch,serial

def main(spec,folder):
    folder.mkdir()
    engine=spec.split(':')[0]
    if engine not in ('cpu','cuda','npu'):raise ValueError(spec)
    if engine!='cpu' and ':' not in spec:raise ValueError('explicit assigned device index required')
    if engine=='npu':
        import torch_npu
        import torch_npu.profiler as prof
    else:import torch.profiler as prof
    dev=torch.device(spec)
    unit=None if engine=='cpu'else getattr(torch,engine)
    if unit:unit.set_device(dev)
    def sync():
        if unit:unit.synchronize()
    def emit(**data):
        with (folder/'steps.jsonl').open('a')as f:print(json.dumps(data),file=f)
    emit(torch=torch.__version__,torch_npu=torch_npu.__version__ if engine=='npu'else None,
         device=spec,stream=str(unit.current_stream()) if unit else None,
         model=unit.get_device_name(dev.index)if unit else None,
         deterministic=torch.are_deterministic_algorithms_enabled())
    activities=[prof.ProfilerActivity.CPU]
    if unit:activities.append(getattr(prof.ProfilerActivity,engine.upper()))
    args=dict(activities=activities,record_shapes=True)
    if engine=='npu':args.update(on_trace_ready=prof.tensorboard_trace_handler(str(folder.resolve())))
    rows=[]
    for k in (4,16,17):
        for tag in ('new','write','out'):
            x,i,s=batch()
            i=i.repeat(5)[:k].contiguous();s=s.repeat(5,1)[:k].contiguous()
            old=x.clone();truth=serial(x,i,s)
            x,i,s=[u.to(dev)for u in (x,i,s)]
            buf=torch.empty_like(x)
            rows.append((f'{tag}/{k}',tag,x,i,s,buf,old,truth))
    sync()
    with torch.no_grad(),prof.profile(**args)as ctx:
        for name,tag,x,i,s,buf,old,truth in rows:
            emit(scope=name,stage='begin',index=i.shape[0],alpha=1,axis=0,
                 args=[dict(size=a.shape,stride=a.stride(),dtype=str(a.dtype),
                         device=str(a.device),offset=a.storage_offset())for a in (x,i,s,buf)])
            with torch.profiler.record_function('six/'+name):
                if tag=='new':y=torch.index_add(x,0,i,s)
                elif tag=='write':y=x.index_add_(0,i,s)
                else:y=torch.index_add(x,0,i,s,out=buf)
                with torch.profiler.record_function('finish/'+name):sync()
            # Readback is deliberately outside the tagged request.
            with torch.profiler.record_function('verify/'+name):
                valid=torch.equal(y.cpu(),truth)and torch.equal(x.cpu(),truth if tag=='write'else old)
                emit(scope=name,stage='verified',ok=valid,alias=[y.data_ptr()==q.data_ptr()for q in (x,buf)])
                if not valid:raise ValueError(name)
    if engine!='npu':ctx.export_chrome_trace(str(folder/'trace.json'))
if __name__=='__main__':main(sys.argv[1],Path(sys.argv[2]))
