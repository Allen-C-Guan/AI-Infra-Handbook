"""Post-study 2 x 2: allow the fixed cohort to use the same accelerated program."""
from pathlib import Path
import os,sys
file=Path(__file__).resolve()
sys.path.insert(0,str(file.parents[1]))
from benchmark import *
def compare2(worker,seed,name):
    work=streams(seed)[name]
    truth0=oracle(work)['records']
    def attempt(key):
        choice,fast=key.split('.')
        t0=now()
        s=Service(work,worker,choice)
        # Policy is already constructed. Only the flag consumed by start() changes.
        if fast=='fast':s.mode='accelerated'
        assert s.pick.mode==choice
        end=s.execute()
        report=s.report(t0,end)
        frames=s.db.frames()
        report.update(order=s.order,error=verify(work,frames,truth0),frames=digest(frames))
        s.close()
        return report
    keys=['fixed.direct','fixed.fast','budget.direct','budget.fast']
    rng=random.Random(seed)
    lines=[]
    for i in range(-2,7):
        rng.shuffle(keys);lines.append({k:attempt(k)for k in keys})
    return dict(warm=lines[:2],rows=lines[2:])
if __name__=='__main__':
    if not __debug__:raise RuntimeError('keep assertions')
    folder=Path(sys.argv[1]).resolve();folder.mkdir();os.chdir(folder)
    os.environ.update(TORCHINDUCTOR_CACHE_DIR=str(folder/'cache'),TORCHINDUCTOR_COMPILE_THREADS='1',MAX_JOBS='1')
    t.set_num_threads(1)
    device='cpu'
    if '--npu'in sys.argv:
        import torch_npu
        assert os.environ.get('ASCEND_RT_VISIBLE_DEVICES','').isdigit()and t.npu.device_count()==1
        t.npu.set_device(0)
        assert '950DT'in t.npu.get_device_name(0)
        device='npu:0'
    w=Executor(device)
    try:
        for seed in [471,472,473]:
            record=dict(device=device,seed=seed,script=hashlib.sha256(file.read_bytes()).hexdigest(),
                        results={k:compare2(w,seed,k)for k in ['steady','ones','mixed']})
            with open(f'{seed}.json','x')as f:json.dump(record,f,allow_nan=False,separators=(',',':'))
            print('measured',device,seed,flush=True)
    finally:w.close()
