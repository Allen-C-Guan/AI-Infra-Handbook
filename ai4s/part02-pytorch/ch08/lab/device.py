"""Optional same-device compare. Always pass a device and a new output path."""
import torch as t,sys,json,time,random,copy,statistics
from pathlib import Path
from plans import update,example,compare,result

def main(spec,out):
    ext=None
    if spec.startswith('npu:'):
        import torch_npu
        ext=torch_npu.__version__
    device=t.device(spec)
    if device.type not in ('cpu','cuda','npu'):raise ValueError(spec)
    engine=None if device.type=='cpu'else getattr(t,device.type)
    if engine:
        if device.index is None:raise ValueError('assigned device required')
        engine.set_device(device)
    t.set_num_threads(1)
    m,z=example();m=m.float().to(device);z=z.float().to(device)
    init=copy.deepcopy(m.state_dict())
    def sync():
        if engine:engine.synchronize()
    with out.open('x')as f:
        def emit(row):print(json.dumps(row),file=f,flush=True)
        emit(dict(torch=t.__version__,torch_npu=ext,requested=spec,dtype='float32',
             model=engine.get_device_name(device.index)if engine else None,
             stream=str(engine.current_stream())if engine else None))
        gold=None
        jobs=['full','immediate','deferred','region']
        rng=random.Random(564)
        for j in range(-2,11):
            if j!=-2:rng.shuffle(jobs)
            for k in jobs:
                m.load_state_dict(init);m.zero_grad(set_to_none=True)
                sync();emit(dict(stage='start',iteration=j,plan=k))
                if engine:
                    engine.reset_peak_memory_stats()
                    base=engine.memory_allocated()
                start=time.perf_counter_ns()
                with t.profiler.record_function('ch08/'+k):
                    loss=update(m,z,k,37,2);sync()
                us=(time.perf_counter_ns()-start)/1000
                peak=engine.max_memory_allocated()-base if engine else None
                now=tuple(v.cpu() for v in result(m,loss))
                del loss
                if gold is None:gold=now
                test=compare(now,gold,2e-5)
                emit(dict(stage='end',iteration=j,plan=k,elapsed_us=us,peak=peak,test=test))
                if not test['accepted']:raise ValueError('failed FP32 comparison')
if __name__=='__main__':main(sys.argv[1],Path(sys.argv[2]))
