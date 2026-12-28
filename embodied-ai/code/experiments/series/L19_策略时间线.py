"""A separate trace capture; does not measure success or run the environment."""
from rig import ROOT,model
import torch,torch_npu
import numpy as np
from time import perf_counter
from statistics import median
from pathlib import Path
import os,json
S=ROOT/'results/series'
trace_dir=ROOT/'.cache/series/trace'
trace_dir.mkdir(exist_ok=True)
TRACE=trace_dir/'oft-profile.json'


def run():
    torch.npu.set_device(0)
    torch.manual_seed(152)
    net,report=model()
    assert not any(report.values())
    with np.load(ROOT/'data/rlinf/probe/obs0.npz') as src:
        task=json.loads((S/'libero/member0.json').read_text())['task']
        inputs=dict(task_descriptions=[task],main_images=torch.from_numpy(src['image'][0:1]),
                    states=torch.from_numpy(src['states'][0:1]))
    os.chdir(trace_dir)
    def one():
        torch.npu.synchronize()
        start=perf_counter()
        with torch.autograd.profiler.record_function("OFT_sample_one"):
            actions,_=net.predict_action_batch(env_obs=inputs,do_sample=True,
                temperature=1.6,top_k=-1,calculate_values=False)
            torch.npu.synchronize()
        return (perf_counter()-start)*1000
    for _ in range(4):one()
    torch.npu.reset_peak_memory_stats(0)
    idle=torch.npu.memory_allocated(0)
    plain=[one() for _ in range(15)]
    active=torch.npu.max_memory_allocated(0)
    reserved=torch.npu.max_memory_reserved(0)
    p=torch_npu.profiler
    with p.profile(activities=[p.ProfilerActivity.CPU,p.ProfilerActivity.NPU],
        schedule=p.schedule(wait=1,warmup=1,active=2,repeat=1),
        on_trace_ready=lambda trace:trace.export_chrome_trace(str(TRACE)),
        record_shapes=False,profile_memory=False,with_stack=False) as prof:
        for _ in range(4):
            one()
            prof.step()
    r=dict(device=torch.npu.get_device_name(0),idle_bytes=idle,peak_allocated=active,
           peak_reserved=reserved,plain_ms=plain,median_ms=median(plain))
    (S/'profile-plain.json').write_text(json.dumps(r,indent=2)+'\n')
    print(r)


if __name__=='__main__':run()
