"""Record generated wrappers, profiler event windows, CPU tensor allocations."""
from query import *
from torch._dynamo.backends.registry import lookup_backend
from torch._inductor import config
import re,gc
def profile(job,tag):
    gc.collect()
    with t.profiler.profile(activities=[t.profiler.ProfilerActivity.CPU],profile_memory=True,record_shapes=True)as prof:
        with t.profiler.record_function('p03/'+tag):
            value=job()
    raw=prof.profiler.kineto_results.events()
    mark,=[e for e in raw if e.name()=='p03/'+tag]
    events=sorted([v for v in raw if mark.start_ns()<=v.start_ns()<=mark.end_ns()],key=lambda v:v.start_ns())
    mem=[e.nbytes() for e in events if e.name()=='[memory]']
    trace=[[e.name,e.input_shapes,e.cpu_memory_usage]for e in prof.events() if
          e.name.startswith(('graph_','aten::mm','aten::addmm','aten::bmm','aten::copy_','aten::clone','aten::index',
              'aten::cat','aten::sum','aten::split','aten::add_','aten::contiguous','## Call CompiledFxGraph','CompiledFunction'))]
    live=peak=0
    for inc in mem:live+=inc;peak=max(peak,live)
    return value,dict(delta=mem,end=live,peak=peak,trace=trace)
def clean(x):
    return re.sub(r'(?:/?[\w.-]+/)+([\w.-]+\.py)',r'\1',str(x))
def evidence(root,compact=False):
    all=[]
    for f in sorted(root.rglob('output_code.py'),key=lambda p:int(p.parent.name.split('.')[-1])):
        code=clean(f.read_text())
        wrapper=code[code.index('def call(self, args)'):].split('def benchmark_compiled_module')[0]
        lines=[[j,s.strip()]for j,s in enumerate(wrapper.splitlines(),1) if
            any(t in s for t in ('empty_strided_cpu(','reinterpret_tensor(','# reuse','extern_kernels.','cpp_fused_','return (','torch.ops.aten.'))]
        role=next(s for s in ('inference','backward','forward')if '_'+s+'_'in f.parent.name)
        item=dict(role=role,lines=lines,wrapper=wrapper)
        if not compact:
            item.update(fx=clean((f.parent/'fx_graph_readable.py').read_text()),
             post=clean((f.parent/'ir_post_fusion.txt').read_text()),
             bodies=re.findall(r'extern "C".*?void\s+kernel\(.*?\n\}',code,re.S))
        all.append(item)
    return all
def patch(root):
    return config.patch({'trace.enabled':True,'trace.debug_dir':str(root),'cpp.enable_kernel_profile':True,'fx_graph_cache':False})
