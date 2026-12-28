"""Separate profiler windows for a warmed nine-frame service. Keep compact task rows only."""
import sys,os,json,csv,hashlib
from pathlib import Path
from decimal import Decimal as D
from collections import Counter
here=Path(__file__).resolve()
lab=here.parents[1]
sys.path.insert(0,str(lab))
from trials import *
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def extract(folder):
    path,=folder.rglob('kernel_details.csv')
    with path.open()as f:rows=sorted(csv.DictReader(f),key=lambda q:D(q['Start Time(us)']))
    base=D(rows[0]['Start Time(us)'])
    sample=[[r['Type'],str(D(r['Start Time(us)'])-base),r['Duration(us)'],r['Stream ID']]for r in rows]
    return dict(source=sha(path),total=len(rows),names=dict(Counter(x[0]for x in sample)),rows=sample)
def profile(api,folder,graph):
    port=Weather('npu:0',graph)
    work=jobs(391);want=independent(work)
    def serve():
        rt=Runtime(work,{'two-field':port},'step',False)
        rt.execute()
        assert rt.store.frames()==want
        rt.close()
        t.npu.synchronize()
        return rt.waves
    serve()
    with api.profile(activities=[api.ProfilerActivity.CPU,api.ProfilerActivity.NPU],
          record_shapes=True,schedule=api.schedule(wait=0,warmup=1,active=1,repeat=1),
          experimental_config=api._ExperimentalConfig(profiler_level=api.ProfilerLevel.Level1),
          on_trace_ready=api.tensorboard_trace_handler(str(folder)))as prof:
        for _ in range(2):
            batches=serve()
            prof.step()
    return dict(batches=batches,**extract(folder))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    import torch_npu as ext
    assert os.environ.get('ASCEND_RT_VISIBLE_DEVICES','').isdigit()and t.npu.device_count()==1
    t.npu.set_device(0);t.set_num_threads(1)
    folder=Path(sys.argv[1]).resolve();folder.mkdir()
    assert '950DT'in t.npu.get_device_name(0)
    out=dict(device=t.npu.get_device_name(0),torch=t.__version__,extension=ext.__version__,script=sha(here),
             backend=sha(lab/'ports.py'),records={})
    for name in ('eager','graph'):
        record=profile(ext.profiler,folder/name,name=='graph')
        out['records'][name]=record
        print('MEASURED',name,record['total'],record['names'],flush=True)
    with (folder/'events.json').open('x')as f:json.dump(out,f,separators=(',',':'))
