"""Optional, separate NPU profiler run. Execute after the mixed wall clock has stopped."""
import sys,os,json,csv,hashlib
from pathlib import Path
from decimal import Decimal as D
from collections import Counter
self=Path(__file__).resolve()
lab=self.parents[1]
sys.path.insert(0,str(lab))
from controller import Driver,t

def extract(folder):
    path,=folder.rglob('kernel_details.csv')
    with path.open()as f:rows=sorted(csv.DictReader(f),key=lambda q:D(q['Start Time(us)']))
    base=D(rows[0]['Start Time(us)'])
    sample=[[r['Type'],str(D(r['Start Time(us)'])-base),r['Duration(us)'],r['Stream ID']]for r in rows]
    return dict(source=hashlib.sha256(path.read_bytes()).hexdigest(),total=len(rows),names=dict(Counter(x[0]for x in sample)),rows=sample)
def profile(api,folder,rate):
    sync=t.npu.synchronize
    # Each separate window measures three complete integrations, no other task or model.
    sync()
    with api.profile(activities=[api.ProfilerActivity.CPU,api.ProfilerActivity.NPU],
          record_shapes=True,schedule=api.schedule(wait=0,warmup=1,active=1,repeat=1),
          experimental_config=api._ExperimentalConfig(profiler_level=api.ProfilerLevel.Level1),
          on_trace_ready=api.tensorboard_trace_handler(str(folder)))as prof:
        for j in range(2):
            counters=[]
            for _ in range(3):
                d=Driver('npu:0',rate);d.run()
                sync()
                counters.append([d.attempt,d.evals,d.state.version])
            prof.step()
    return dict(counts=counters,**extract(folder))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    import torch_npu as ext
    assert os.environ.get('ASCEND_RT_VISIBLE_DEVICES','').isdigit()and t.npu.device_count()==1
    t.npu.set_device(0);t.set_num_threads(1)
    folder=Path(sys.argv[1]).resolve();folder.mkdir()
    assert '950DT'in t.npu.get_device_name(0)
    def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
    out=dict(device=t.npu.get_device_name(0),torch=t.__version__,extension=ext.__version__,profile=sha(self),
        controller=sha(lab/'controller.py'),records={})
    for r in (.25,1,8):
        v=profile(ext.profiler,folder/str(r),r)
        out['records'][str(r)]=v
        print('MEASURED',r,v['total'],v['names'],flush=True)
    with (folder/'events.json').open('x')as f:json.dump(out,f,separators=(',',':'))
