"""Warm all six sizes. Inspect actual TorchAir staging, GE hints and issued tasks separately."""
from specimen import *
from unittest.mock import patch
from decimal import Decimal
import csv

def setup():
    import torch_npu
    if t.npu.device_count()!=1:raise RuntimeError('one allocated device must be visible')
    t.npu.set_device(0)
    sys.path.insert(0,str(Path(torch_npu.__file__).parent/'dynamo'))
    import torchair
    return torchair,torch_npu

def trace(path):
    folder,=path.glob("*/ASCEND_PROFILER_OUTPUT")
    f=folder/'kernel_details.csv'
    g=folder/'trace_view.json'
    events=json.loads(g.read_text(),parse_float=str)
    spans=[z for z in events if z.get('ph')=='X'and z.get('name','').startswith('mesh15/')]
    origin=Decimal(spans[0]['ts'])
    rows=[]
    with f.open() as data:
        for z in csv.DictReader(data):
            start=Decimal(z['Start Time(us)']);end=start+Decimal(z['Duration(us)'])
            matches=[ev for ev in events if ev.get('ph')=='X'and ev.get('name')==z['Name']and Decimal(ev['ts'])==start]
            inside=[s for s in spans if Decimal(s['ts'])<=start and end<=Decimal(s['ts'])+Decimal(s['dur'])+Decimal('.02')]
            rows.append(dict(name=z['Name'],us=z['Duration(us)'],begin=str(start-origin),
                   region=inside[0]['name']if len(inside)==1 else None,
                   model=matches[0]['args'].get('Model Id')if len(matches)==1 else None,
                   input=z['Input Shapes'],output=z['Output Shapes']))
    return dict(spans=[[v['name'],str(Decimal(v['ts'])-origin),v['dur']]for v in spans],
                events=rows,sha=[hashlib.sha256(v.read_bytes()).hexdigest()for v in (f,g)])
def test(mode,air,ext,xs,ref,dest):
    t._dynamo.reset()
    from torchair._ge_concrete_graph.fx2ge_converter import GeConcreteGraph as G
    backend=air.get_npu_backend()
    result=dict(fx=[],build=[],calls=[],runs=[],options=[])
    def receive(gm,args):
        result['fx'].append(graph(gm))
        return backend(gm,args)
    def options(self,*args,**kw):
        local,other=orig_opts(self,*args,**kw)
        result['options'].append({k:v for k,v in local.items()if 'shape'in k.lower()or 'range'in k.lower()})
        return local,other
    def build(self,*args,**kw):
        first=not self._is_compiled
        if first:
            note=dict(graph=self.graph.name,types=[op.type for op in self.graph.op],
                inputs=[dict(shape=list(v.shape),actual=list(v.real_shape),device=v.device_type) for v in self._input_info_list],
                data=[[a.name,list(a.output_desc[0].shape.dim)]for a in self.graph.op if a.type=='Data'])
        x=orig_build(self,*args,**kw)
        if first:result['build'].append(note)
        return x
    def go(self,*args,**kw):
        y=orig_call(self,*args,**kw)
        result['calls'].append([self.graph.name,[scope(v)for v in args]])
        return y
    orig_build=G.compile;orig_call=G.__call__;orig_opts=G._normalize_ge_option
    data=[tuple(v.to('npu:0')for v in x)for x in xs]
    prepare(mode,data)
    ready=[pack(*x)for x in data]if mode=='bucket'else [None]*len(data)
    with patch.object(G,'compile',build),patch.object(G,'__call__',go),patch.object(G,'_normalize_ge_option',options):
        fn=make(mode,receive)
        for j in list(range(7))+[0,2,1]:
            y=call(fn,mode,data[j],ready[j]);t.npu.synchronize()
            diff=compatible(y.cpu(),ref[j])
            result['runs'].append([j,len(result['fx']),len(result['build']),len(result['calls']),diff])
    if mode in ('static','dynamic','bucket'):
        # Both endpoints are synchronized; no compile or input packing inside the spans.
        t.npu.synchronize()
        pr=ext.profiler;loc=dest/mode
        marks=[]
        with pr.profile(activities=[pr.ProfilerActivity.CPU,pr.ProfilerActivity.NPU],record_shapes=True,
                        on_trace_ready=pr.tensorboard_trace_handler(str(loc))):
            for j in [0,1,2]:
                with t.profiler.record_function(f'mesh15/{mode}/{j}'):
                    y=call(fn,mode,data[j],ready[j])
                    t.npu.synchronize()
                    marks.append(y)
        for j,y in enumerate(marks):compatible(y.cpu(),ref[j])
        result['profile']=trace(loc)
    return result
def main(src,dest,modes):
    dest=dest.resolve();dest.mkdir()
    air,ext=setup()
    from torchair._ge_concrete_graph import fx2ge_converter as conv,utils
    from torchair import npu_fx_compiler as fx
    z=dict(source=load(src/'source.json'),torch=t.__version__,ext=ext.__version__,rev=ext.version.git_version,
            model=t.npu.get_device_name(0),runs={},
            files={m.__name__:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()for m in (fx,conv,utils)})
    data=inputs(src)
    ref=[reference(x)[0]for x in data]
    for mode in modes:
        r=z['runs'][mode]=test(mode,air,ext,data,ref,dest)
        dump(dest/(mode+'.json'),r)
        print('CASE',mode,len(r['fx']),len(r['build']),len(r['calls']),len(r.get('profile',{}).get('events',[])),flush=True)
    dump(dest/'result.json',z)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:] or K)
