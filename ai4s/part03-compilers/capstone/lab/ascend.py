"""Task window for one physical card, outside pure timing."""
from query import *
from unittest.mock import patch

def initialize():
    import torch_npu
    if t.npu.device_count()!=1:raise RuntimeError("select a single assigned card")
    t.npu.set_device(0)
    sys.path.insert(0,str(Path(torch_npu.__file__).parent/'dynamo'))
    import torchair
    t.npu.matmul.allow_hf32=False
    return torchair,torch_npu
from decimal import Decimal
import csv,gc

def extract(folder):
    folder,=folder.glob('*/ASCEND_PROFILER_OUTPUT')
    src=folder/'kernel_details.csv'
    events=folder/'trace_view.json'
    tr=json.loads(events.read_text(),parse_float=str)
    spans=[s for s in tr if s.get('ph')=='X'and s.get('name','').startswith('p03/')]
    intervals=[(s['name'].split('/')[-1],Decimal(s['ts']),Decimal(s['ts'])+Decimal(s['dur']))for s in spans]
    origin=intervals[0][1]
    trace={}
    for s in tr:
        if s.get('ph')=='X':trace.setdefault((s['name'],Decimal(s['ts'])),[]).append(s)
    kernels=[]
    with src.open()as f:
        for line in csv.DictReader(f):
            a=Decimal(line['Start Time(us)']);b=a+Decimal(line['Duration(us)'])
            part=[k for k,l,r in intervals if l<=a and b<=r+Decimal('.02')]
            matches=trace.get((line['Name'],a),[])
            v=matches[0].get('args',{})if len(matches)==1 else {}
            kernels.append(dict(case=part[0] if len(part)==1 else None,name=line['Name'],model=v.get('Model Id'),
                 task=v.get('Task Type'),start=str(a-origin),duration=str(b-a),inputs=line['Input Shapes'],
                 types=line['Input Data Types'],outputs=line['Output Shapes']))
    return dict(kernel_sha=digest(src.read_bytes()),time_sha=digest(events.read_bytes()),
        windows=[[k,str(a-origin),str(b-origin)]for k,a,b in intervals],tasks=kernels)
def peak(job):
    gc.collect()
    t.npu.synchronize()
    t.npu.reset_peak_memory_stats()
    a=t.npu.memory_allocated()
    out=job();t.npu.synchronize()
    return out,dict(base=a,peak=t.npu.max_memory_allocated()-a,end=t.npu.memory_allocated()-a)
