"""Record warmed tasks on a complete forward and backward call. This clock is separate."""
from port import *
from collections import Counter
from decimal import Decimal
import csv
def profile(folder,flag,api):
    n=src['n'];args=tensors(src,dev);const=fixed(n,dev)
    def one():
        out=execute(args,n,const,flag);sync()
        return out
    one()
    with api.profile(activities=[api.ProfilerActivity.CPU,api.ProfilerActivity.NPU],record_shapes=True,
         experimental_config=api._ExperimentalConfig(profiler_level=api.ProfilerLevel.Level1),
         schedule=api.schedule(wait=0,warmup=1,active=1,repeat=1),
         on_trace_ready=api.tensorboard_trace_handler(str(folder)))as prof:
        for _ in range(2):
            v=one();prof.step()
    e=[gap(x,y)for x,y in zip(v,src['output'],strict=True)]
    assert max(e)<3e-4
    csvfile,=folder.rglob('kernel_details.csv')
    with csvfile.open()as f:rows=sorted(csv.DictReader(f),key=lambda x:Decimal(x['Start Time(us)']))
    base=Decimal(rows[0]['Start Time(us)'])
    fields=[[q['Type'],str(Decimal(q['Start Time(us)'])-base),q['Duration(us)'],q['Stream ID'],q['Task ID']]for q in rows]
    trace,=folder.rglob('trace_view.json')
    host=Counter(t['name']for t in json.loads(trace.read_text())if 'fft'in str(t.get('name')).lower()and t.get('ph')=='X')
    return dict(counts=dict(Counter(x[0]for x in fields)),host=dict(host),rows=fields,sha=sha(csvfile),error=e)
if __name__=='__main__':
    dev,sync,info=configure(True)
    import torch_npu
    p=Path(sys.argv[1]).resolve();out=Path(sys.argv[2]).resolve();out.mkdir();os.chdir(out)
    src=json.loads(p.read_text());assert src['n']==8
    z=dict(source=sha(p),config=info,code=sha(Path(__file__)))
    for k in [0,1]:
        z[str(k)]=profile(out/str(k),k,torch_npu.profiler)
        print('observed',k,len(z[str(k)]['rows']),flush=True)
    with (out/'diagnosis.json').open('x')as f:json.dump(z,f,separators=(',',':'))
