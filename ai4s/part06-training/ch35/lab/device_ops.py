"""Use distinguishable device matrix shapes to bracket the real work. No timing claims."""
from cut import *
import csv
from decimal import Decimal as D
names=['plain','step','region','selective','both']
def extract(folder):
    f,=folder.rglob('kernel_details.csv')
    with f.open()as a:
        rows=sorted(csv.DictReader(a),key=lambda v:D(v['Start Time(us)']))
    ops=[[v['Type'],v['Input Shapes'],v['Duration(us)'],v['Stream ID']]for v in rows]
    marks=[i for i,r in enumerate(ops)if 'MatMul'in r[0]and '64,64'in r[1]]
    assert len(marks)==11,(len(marks),ops[:15])
    return dict(source=sha(f.read_bytes()),markers=[ops[i]for i in marks],
        regions={k:{stage:ops[marks[i*2+j]+1:marks[i*2+j+1]]for j,stage in enumerate(['forward','backward'])}for i,k in enumerate(names)})
def trace(root):
    import torch_npu
    api=torch_npu.profiler
    a=t.eye(64,device='npu:0')
    def mark():
        t.npu.synchronize()
        t.mm(a,a)
        t.npu.synchronize()
    for name in names:probe('npu:0',name)
    mark()
    with api.profile(activities=[api.ProfilerActivity.CPU,api.ProfilerActivity.NPU],
          experimental_config=api._ExperimentalConfig(profiler_level=api.ProfilerLevel.Level1),
          schedule=api.schedule(wait=0,warmup=1,active=1,repeat=1),
          record_shapes=True,on_trace_ready=api.tensorboard_trace_handler(str(root)))as p:
        for _ in range(2):
            for name in names:
                mark()
                probe('npu:0',name,mark,False)
            mark()
            p.step()
    return extract(root)
if __name__=='__main__':
    import torch_npu
    t.npu.set_device(0);t.npu.matmul.allow_hf32=False
    save(sys.argv[1],trace(Path(sys.argv[2]).resolve()))
