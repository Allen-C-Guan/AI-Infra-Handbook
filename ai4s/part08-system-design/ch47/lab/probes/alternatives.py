"""Exploration after the primary trial. Preserve all outputs, budgets and measurements."""
import os,sys
from pathlib import Path
script=Path(__file__).resolve()
sys.path.insert(0,str(script.parents[1]))
from benchmark import *

class DeadlineOnly(Policy):
    def issue(self,ready,states,desk,tick):
        self.since.clear()
        return super().issue(ready,states,desk,tick)

class Interpose(Policy):
    """Borrow the cohort for one round only when its signature admits a one-step urgent request."""
    def issue(self,ready,states,desk,tick):
        held=[k for k in self.prev if k in ready]
        if len(held)==2:
            def match(k):
                r=desk.request(k)
                return (k not in held and desk.gates[k]==desk.gates[held[0]]and
                    r.frames-states[k].version==1 and r.deadline<=tick+1)
            urgent=sorted(filter(match,ready),key=lambda k:(desk.request(k).deadline,k))
            if urgent:return [urgent[0],held[0]],[]
        return super().issue(ready,states,desk,tick)

def variant(w,work,ref,name):
    t0=now()
    mode='budget'if name in ('priority','no_age')else 'fixed'
    s=Service(work,w,mode)
    if name=='no_age':s.pick=DeadlineOnly(mode,512)
    if name=='insert':s.pick=Interpose(mode,512)
    end=s.execute()
    q=s.report(t0,end)
    for key in ['longest']:q.pop(key) # the replacement policies do not fill the wait ledger
    q.update(order=s.order,check=verify(work,s.db.frames(),ref))
    s.close()
    return q
def compare_policies(worker,seed,all_arrive):
    work=streams(seed)['mixed']
    if all_arrive:work=tuple(replace(r,arrival=0)for r in work)
    ref=oracle(work)['records']
    keys=['fixed','priority','no_age','insert']
    rng=random.Random(seed+int(all_arrive))
    data=[]
    for _ in range(9):
        rng.shuffle(keys)
        data.append({k:variant(worker,work,ref,k)for k in keys})
    return dict(manifest=catalog(work),warm=data[:2],rows=data[2:])
if __name__=='__main__':
    if not __debug__:raise RuntimeError('keep assertions')
    t.set_num_threads(1)
    folder=Path(sys.argv[1]).resolve();folder.mkdir();os.chdir(folder)
    dev='cpu'
    if '--npu'in sys.argv:
        import torch_npu
        assert os.environ.get('ASCEND_RT_VISIBLE_DEVICES','').isdigit()and t.npu.device_count()==1
        t.npu.set_device(0)
        assert '950DT'in t.npu.get_device_name(0)
        dev='npu:0'
    worker=Executor(dev)
    try:
        for seed in [471,472,473]:
            q=dict(device=dev,seed=seed,script=hashlib.sha256(script.read_bytes()).hexdigest(),
                   staged=compare_policies(worker,seed,False),simultaneous=compare_policies(worker,seed,True))
            with open(str(seed)+'.json','x')as f:json.dump(q,f,allow_nan=False,separators=(',',':'))
            print('compared',dev,seed,flush=True)
    finally:worker.close()
