"""Keep exactly the same persistent input for eager and captured execution. Output storage can still differ."""
import os,sys,json,random,hashlib
from pathlib import Path
self=Path(__file__).resolve()
sys.path.insert(0,str(self.parents[1]))
from trials import *
import activity
class Kept(Weather):
    def workspace(self,p):
        if p not in self.pool:self.pool[p]=Workspace(p,self.dev,self.writer)
        return self.pool[p]

def measure(dev,seed):
    keys=['step','step-kept','step-graph']
    ports={k:(Weather if k=='step'else Kept)(dev,k=='step-graph')for k in keys}
    w=jobs(seed);answer=independent(w)
    schedule=[];rng=random.Random(seed)
    for i in range(-3,17):
        rng.shuffle(keys)
        schedule.append({k:sample(dev,w,ports,k,answer)for k in keys})
    return dict(seed=seed,warm=3,trials=schedule)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    import torch_npu as ext
    assert os.environ.get('ASCEND_RT_VISIBLE_DEVICES','').isdigit()and t.npu.device_count()==1
    t.npu.set_device(0);t.set_num_threads(1)
    folder=Path(sys.argv[1]).resolve();folder.mkdir()
    assert '950DT'in t.npu.get_device_name(0)
    out=dict(device=t.npu.get_device_name(0),script=activity.sha(self),backend=activity.sha(self.parents[1]/'ports.py'),
             results=[measure('npu:0',seed)for seed in [431,432,433]])
    with (folder/'time.json').open('x')as f:json.dump(out,f,separators=(',',':'))
    activity.Weather=Kept
    with (folder/'events.json').open('x')as f:json.dump(activity.profile(ext.profiler,folder/'kept',False),f,separators=(',',':'))
    print('measured kept',flush=True)
