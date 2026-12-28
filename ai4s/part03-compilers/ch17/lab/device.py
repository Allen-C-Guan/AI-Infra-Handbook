"""Task window for one physical card, outside pure timing."""
from problem import *
from route import closed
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
    spans=[s for s in tr if s.get('ph')=='X'and s.get('name','').startswith('ch17/')]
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
def submit(self,*args):
    return [[op.name,op.type,list(op.input)]for op in self.graph.op]
def main(root):
    air,ext=initialize()
    from torchair._ge_concrete_graph.fx2ge_converter import GeConcreteGraph as G
    original=G.compile
    parse=G.parse_node
    root=root.resolve();root.mkdir()
    z=dict(torch=t.__version__,extension=ext.__version__,device=t.npu.get_device_name(0),hf32=t.npu.matmul.allow_hf32,cases={})
    t._dynamo.config.recompile_limit=16
    pending={}
    for train in (False,True):
        xs=features(128,768,32,'random')
        up=t.sin(t.arange(768*32)).view(768,32)*.1 if train else None
        expected=step(direct,trainable(xs,train=train),up)
        inp=trainable(xs,'npu:0',train)
        dy=up.to('npu:0') if train else None
        for key in ('plain','hand','base','fx','lower_hand','select_base','select_fx'):
            tag=f'{int(train)}_{key}';events=[]
            fn=project if key in ('hand','lower_hand')else direct
            r=z['cases'][tag]=dict(graphs=events,stages=[],visits=[])
            if key not in ('plain','hand'):
                fn=t.compile(fn,backend=closed(events,key.endswith('fx'),air.get_npu_backend(),key.startswith('select_')),fullgraph=True,dynamic=False)
            def job(f=fn,args=inp,v=dy):return step(f,args,v)
            def collect(obj,*a,**kw):
                if not obj._is_compiled:r['stages'].append(submit(obj))
                return original(obj,*a,**kw)
            def visit(obj,target,args,kwargs,meta_outputs):
                row=dict(target=str(target));r['visits'].append(row)
                start=len(obj.graph.op)
                try:y=parse(obj,target,args,kwargs,meta_outputs)
                except Exception as exc:
                    row['error']=str(exc)[:160];raise
                row['new']=[op.type for op in obj.graph.op[start:]]
                return y
            with patch.object(G,'compile',collect),patch.object(G,'parse_node',visit):
                try:out=job();t.npu.synchronize()
                except Exception as err:
                    r['failure']=[type(err).__name__,str(err)[:460]]
                    print('FAILED',tag,r['failure'],flush=True)
                    continue
            r['first']=compare(out,expected,atol=3e-5);del out
            val,r['alloc']=peak(job)
            r['errors']=compare(val,expected,atol=3e-5);del val
            pending[tag]=job
            print('PASS',tag,[v['rewritten']for v in events],[len(u)for u in r['stages']],r['alloc'],max(r['errors']),flush=True)
    pr=ext.profiler
    with pr.profile(activities=[pr.ProfilerActivity.CPU,pr.ProfilerActivity.NPU],record_shapes=True,
                    on_trace_ready=pr.tensorboard_trace_handler(str(root/'trace'))):
        for key,job in pending.items():
            with t.profiler.record_function('ch17/'+key):
                out=job();t.npu.synchronize()
            del out
    z.update(extract(root/'trace'))
    save(root/'result.json',z)
    for k in pending:
        tasks=[v['name']for v in z['tasks']if v['case']==k]
        print('DEV',k,len(tasks),tasks[:12],flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
