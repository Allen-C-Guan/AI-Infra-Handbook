"""Separate scheduled capture. Keep the original unscheduled capture unchanged."""
from timeline import collect
from advance import *

def run(i,n,dev,p,seed,sync):
    assert dev!='cpu' and n==2
    import torch_npu
    q=torch_npu.profiler
    conf=q._ExperimentalConfig(profiler_level=q.ProfilerLevel.Level1)
    inputs={size:data(*size,seed)[0].chunk(2)[i].to(dev)for size in [(5,16384),(32,131072)]}
    jobs=[(h,c,k)for h,c in inputs for k in ('early','late','wide')]
    order=[]
    rng=random.Random(seed)
    with q.profile(activities=[q.ProfilerActivity.CPU,q.ProfilerActivity.NPU],record_shapes=True,
          schedule=q.schedule(wait=0,warmup=1,active=3,repeat=1),
          experimental_config=conf,on_trace_ready=q.tensorboard_trace_handler(str(p/'profile'))) as cap:
        for epoch in range(4):
            if epoch:rng.shuffle(jobs)
            for h,c,k in jobs:
                sync();dist.barrier();sync()
                tag=f'{h}/{c}/{k}'
                with t.profiler.record_function(('capture/' if epoch else 'warmup/')+tag):
                    y=two_frames(inputs[h,c],i,k,trace=True);sync()
                del y
                if epoch:order.append(tag)
            cap.step()
    path,=(p/'profile').rglob('trace_view.json')
    ans=collect(path,order)
    ans['detail_source']=sha(Path(__file__).read_bytes())
    return ans
if __name__=='__main__':trial(run)
