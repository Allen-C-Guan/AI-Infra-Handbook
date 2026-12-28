"""A separate profiler clock on a warmed two-stream execution path."""
from pathlib import Path
import sys,os,json,csv,hashlib
from decimal import Decimal as D
script=Path(__file__).resolve()
sys.path.insert(0,str(script.parents[1]))
from benchmark import *
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def extract(p):
    path,=p.rglob('kernel_details.csv')
    with path.open()as f:rows=sorted(csv.DictReader(f),key=lambda r:D(r['Start Time(us)']))
    base=D(rows[0]['Start Time(us)'])
    vals=[[r['Type'],str(D(r['Start Time(us)'])-base),r['Duration(us)'],r['Stream ID'],r['Task ID']]for r in rows]
    return dict(source=sha(path),rows=vals,names=dict(Counter(x[0]for x in vals)),streams=dict(Counter(x[3]for x in vals)))
def profile(api,folder,mode):
    w=Executor('npu:0')
    work=streams(471)['mixed'];ref=oracle(work)['records']
    def one():return serve(w,mode,work,ref,True)
    try:
        one()
        with api.profile(activities=[api.ProfilerActivity.CPU,api.ProfilerActivity.NPU],
                  record_shapes=True,schedule=api.schedule(wait=0,warmup=1,active=1,repeat=1),
                  experimental_config=api._ExperimentalConfig(profiler_level=api.ProfilerLevel.Level1),
                  on_trace_ready=api.tensorboard_trace_handler(str(folder)))as prof:
            for _ in range(2):
                z=one();prof.step()
        return dict(order=z['order'],batches=z['steps'],frames=z['frames'],**extract(folder))
    finally:w.close()
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    import torch_npu as ext
    assert os.environ.get('ASCEND_RT_VISIBLE_DEVICES','').isdigit()and t.npu.device_count()==1
    t.npu.set_device(0);t.set_num_threads(1)
    folder=Path(sys.argv[1]).resolve();folder.mkdir();os.chdir(folder)
    assert '950DT'in t.npu.get_device_name(0)
    out=dict(device=t.npu.get_device_name(0),torch=t.__version__,extension=ext.__version__,script=sha(script),records={})
    for k in ['budget','accelerated']:
        out['records'][k]=profile(ext.profiler,folder/k,k)
        print('captured',k,len(out['records'][k]['rows']),out['records'][k]['streams'],flush=True)
    with (folder/'events.json').open('x')as f:json.dump(out,f,separators=(',',':'))
