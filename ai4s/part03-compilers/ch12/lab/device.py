"""One request per log record. Keep host work, device activity and completion separate."""
import argparse,json,sys,os
from pathlib import Path
import torch as t
from fields import (mesh,mesh_args,spectrum,spectrum_args,physics,pin_args,roll,ring_args,flat,signature)

def main(spec,out,mode,key,trace):
    if not __debug__:raise RuntimeError('enable assertions')
    if not out.parent.exists():raise FileNotFoundError(out.parent)
    with out.open('x'):pass
    def note(**data):
        with out.open('a')as f:print(json.dumps(data),file=f)
    extension=None
    if spec.startswith('npu:'):
        import torch_npu
        extension=torch_npu.__version__
    dev=t.device(spec)
    if dev.type not in ('cpu','npu','cuda'):raise ValueError(spec)
    unit=None if dev.type=='cpu'else getattr(t,dev.type)
    if unit and dev.index is None:raise ValueError('use an assigned device number')
    if unit:unit.set_device(dev)
    if unit is None:t.set_num_threads(1)
    def wait():
        if unit:unit.synchronize()
    def train(x,p):return t.func.grad_and_value(physics,argnums=1)(x,p)
    plans={'mesh':(mesh,mesh_args()),'history':(lambda x,w:roll(x,w,True),ring_args()),
           'fft8':(spectrum,spectrum_args()),'pin':(train,pin_args())}
    note(stage='environment',torch=t.__version__,extension=extension,device=spec,mode=mode,
          model=unit.get_device_name(dev.index)if unit else None)
    for name,(fn,host) in plans.items():
        if name!=key and key!='all':continue
        ref=fn(*host)
        req=name+'-'+mode
        note(stage='entry',request=req,inputs=signature(host),values=flat(host))
        args=tuple(v.to(dev)for v in host)
        if mode=='compiled':
            if dev.type=='npu':
                sys.path.insert(0,str(Path(torch_npu.__file__).parent/'dynamo'))
                import torchair
                backend=torchair.get_npu_backend()
            else:backend='inductor'
            op=t.compile(fn,backend=backend,fullgraph=True)
        else:op=fn
        note(stage='prepare',request=req)
        op(*args);wait()
        from contextlib import nullcontext
        activity=nullcontext()
        if trace:
            target=trace/req;target.mkdir(parents=True)
            if dev.type=='npu':
                pr=torch_npu.profiler
                activity=pr.profile(activities=[pr.ProfilerActivity.CPU,pr.ProfilerActivity.NPU],
                    record_shapes=True,on_trace_ready=pr.tensorboard_trace_handler(str(target)))
            else:
                units=[t.profiler.ProfilerActivity.CPU]
                if dev.type=='cuda':units.append(t.profiler.ProfilerActivity.CUDA)
                activity=t.profiler.profile(activities=units,record_shapes=True)
        note(stage='submit',request=req,stream=str(unit.current_stream())if unit else None)
        with activity as p:
            with t.profiler.record_function('read12/'+req):
                result=op(*args)
                wait()
        if trace and dev.type!='npu':p.export_chrome_trace(str(target/'trace.json'))
        note(stage='ready',request=req,outputs=signature(result))
        cpu=t.utils._pytree.tree_map(lambda x:x.detach().cpu(),result)
        t.testing.assert_close(cpu,ref,atol=2e-5 if name=='fft8'else 1e-6,rtol=2e-5 if name=='fft8'else 1e-6)
        note(stage='checked',request=req,values=flat(cpu),trace=bool(trace))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('device');p.add_argument('out',type=Path)
    p.add_argument('--mode',choices=['eager','compiled'],default='eager')
    p.add_argument('--case',choices=['mesh','history','fft8','pin','all'],default='all')
    p.add_argument('--trace',type=Path)
    cfg=p.parse_args()
    main(cfg.device,cfg.out.resolve(),cfg.mode,cfg.case,cfg.trace)
