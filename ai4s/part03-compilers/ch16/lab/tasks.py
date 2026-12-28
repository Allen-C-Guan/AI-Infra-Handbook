"""Separate pre-warmed device traces and allocator peaks. Record table identity and output contracts."""
from ge import initialize
from program import *
from decimal import Decimal
import csv,gc

def extract(folder):
    folder,=folder.glob('*/ASCEND_PROFILER_OUTPUT')
    src=folder/'kernel_details.csv'
    events=folder/'trace_view.json'
    tr=json.loads(events.read_text(),parse_float=str)
    spans=[s for s in tr if s.get('ph')=='X'and s.get('name','').startswith('ch16/')]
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
    return dict(kernel_sha=sha(src.read_bytes()),time_sha=sha(events.read_bytes()),
        windows=[[k,str(a-origin),str(b-origin)]for k,a,b in intervals],tasks=kernels)
def prepare(keys,air,device='npu:0'):
    jobs={}
    for key in keys:
        name=key.split('-')[0]
        train=key.endswith('-train')or name in ('objective','split_loss')
        args,w,ref=setup(name,device,train)
        op=function(name)
        if not key.endswith('-eager'):
            op=t.compile(op,backend=air.get_npu_backend() if air else 'inductor',dynamic=False,fullgraph=True)
        jobs[key]=(op,name,args,w,train,ref)
    return jobs
TESTS=SPARSE+['direct64-eager','direct32-eager','direct64-train','direct32-train','slots64-train',
     'by_slices','slice_history','split_loss','ring-eager']
def main(root):
    root=root.resolve();root.mkdir()
    air,ext=initialize()
    jobs=prepare(TESTS,air)
    wait=t.npu.synchronize
    data=dict(model=t.npu.get_device_name(0),cases={})
    for key,job in jobs.items():
        for _ in range(2):
            y=execute(*job[:-1]);wait()
            result(y,job[2],job[-1]);del y
        gc.collect();wait()
        t.npu.reset_peak_memory_stats()
        start=t.npu.memory_allocated()
        y=execute(*job[:-1]);wait()
        high=t.npu.max_memory_allocated();alive=t.npu.memory_allocated()
        data['cases'][key]=dict(base=start,peak=high-start,end=alive-start,answer=result(y,job[2],job[-1]))
        del y
        print('MEM',key,high-start,alive-start,flush=True)
    pr=ext.profiler
    with pr.profile(activities=[pr.ProfilerActivity.CPU,pr.ProfilerActivity.NPU],record_shapes=True,
          on_trace_ready=pr.tensorboard_trace_handler(str(root/'profile'))):
        for key,job in jobs.items():
            with t.profiler.record_function('ch16/'+key):
                y=execute(*job[:-1]);wait()
            del y
    data.update(extract(root/'profile'))
    for k in jobs:
        names=[e['name'] for e in data['tasks'] if e['case']==k]
        print('KERNEL',k,len(names),names[:10],flush=True)
    dump(root/'result.json',data)
if __name__=='__main__':main(Path(sys.argv[1]))
