"""CPU observations inside the compiled program. No diagnostic hooks in latency measurements."""
from pathlib import Path
import json,re,os,sys
import torch as t
from torch._inductor import config
from sample import batch,write,oracle,validate_shape
from capture import Backend,canon,flat,describe
from routes import ALTERNATIVES,pack,reduce_rows,Layout,finish
from front import guarded,inferred,checked_size,compact

def program(f):
    text=canon(f.read_text())
    start=text.index('def call(self, args)')
    wrapper=text[start:].split('def benchmark_compiled_module')[0]
    lines=[[n,l.strip()]for n,l in enumerate(wrapper.splitlines(),1)
           if any(z in l for z in ['.item()','if ','cpp_fused_','torch.ops.','empty_strided_cpu','return ','assert_scalar','_local_scalar_dense']) and not l.strip().startswith('#')]
    kernels=re.findall(r'extern "C".*?void\s+kernel\(.*?\n\}',text,re.S)
    branches=re.findall(r'def (?:true|false)_graph_\d+\(args\):.*?\n    return [^\n]+',text,re.S)
    return dict(wrapper=wrapper,lines=lines,kernels=kernels,branches=branches,
        lowered=canon((f.parent/'fx_graph_transformed.py').read_text()))

def trace(fn,args):
    outcome=None;error=None
    with t.profiler.profile(activities=[t.profiler.ProfilerActivity.CPU],record_shapes=True)as p:
        try:
            with t.profiler.record_function('candidate'):outcome=fn(*args)
        except Exception as e:error=describe(e)
    return dict(events=[[e.name,e.cpu_parent.name if e.cpu_parent else None]for e in p.events()],
           payload=flat(outcome),error=error)
def run(name,root):
    t._dynamo.reset()
    paths={'plain':reduce_rows,'guarded':guarded,'inferred':inferred,'compact':compact,
           'check':checked_size,**ALTERNATIVES}
    fn=paths[name]
    spy=Backend('inductor')
    folder=root/name
    out={}
    with config.patch({'trace.enabled':True,'trace.debug_dir':str(folder),
        'cpp.enable_kernel_profile':True,'fx_graph_cache':False}):
        job=t.compile(fn,backend=spy,fullgraph=name!='guarded',dynamic=False)
        for req in ('tail','past' if name in (*ALTERNATIVES,'check')else 'last'):
            inp=batch(req)
            validate_shape(*inp)
            if name=='plain':
                plan=Layout(*inp,4,req);inp=(inp[0],*plan.inputs())
            if name=='bucket':inp=pack(*inp,4,4)
            spy.request=req
            if req!='past':job(*inp)
            raw=trace(job,inp)
            if name in ALTERNATIVES:
                raw['approved']=raw['payload'][0] if raw['error'] is None else None
            out[req]=raw
    programs=[program(f)for f in sorted(folder.rglob('output_code.py'),key=lambda v:int(v.parent.name.split('.')[-1]))]
    print(name,len(programs),[[e[0][:64]for e in q['events']if '_cpp_fused'in e[0] or
           e[0] in ['aten::item','aten::_local_scalar_dense','course13::checked_sum','aten::index_add']]for q in out.values()],flush=True)
    return dict(runs=out,graphs=spy.graphs,calls=spy.executions,programs=programs)

def main(root):
    t.set_num_threads(1);root=root.resolve();root.mkdir()
    os.environ['TORCHINDUCTOR_CACHE_DIR']=str(root/'cache')
    records={k:run(k,root) for k in ['inferred','guarded','plain','check',*ALTERNATIVES,'compact']}
    write(root/'result.json',records)
if __name__=='__main__':main(Path(sys.argv[1]))
