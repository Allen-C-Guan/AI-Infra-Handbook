"""Record generated wrappers, profiler event windows, CPU tensor allocations."""
from problem import *
from torch._dynamo.backends.registry import lookup_backend
from torch._inductor import config
import ast,gc
def profile(job,tag):
    gc.collect()
    with t.profiler.profile(activities=[t.profiler.ProfilerActivity.CPU],profile_memory=True,record_shapes=True)as prof:
        with t.profiler.record_function('ch17/'+tag):
            value=job()
    raw=prof.profiler.kineto_results.events()
    mark,=[e for e in raw if e.name()=='ch17/'+tag]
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
def run(root):
    root=root.resolve();root.mkdir()
    os.environ['TORCHINDUCTOR_CACHE_DIR']=str(root/'cache')
    t.set_num_threads(1)
    z=dict(rev=t.version.git_version,torch=t.__version__,cases={})
    for n,m,f,w in [(128,768,32,32),(257,57,33,29)]:
        a=features(n,m,f,'random',h=w)
        for train in [False,True]:
            inputs=trainable(a,train=train)
            up=t.sin(t.arange(m*w)).view(m,w)*.1 if train else None
            baseline=step(direct,inputs,up)
            for k in ['plain','hand','base','fx','lower_hand']:
                t._dynamo.reset()
                tag=f'{n}_{int(train)}_{k}'
                dest=root/tag;events=[]
                fn=project if k in ('hand','lower_hand')else direct
                if k not in ('plain','hand'):
                    fn=t.compile(fn,backend=backend(events,k=='fx',lookup_backend('inductor')),fullgraph=True,dynamic=False)
                def job():return step(fn,inputs,up)
                with patch(dest):
                    compare(job(),baseline)
                    result,mem=profile(job,tag)
                    errors=compare(result,baseline);del result
                programs=evidence(dest)
                z['cases'][tag]=dict(graphs=events,errors=errors,alloc=mem,programs=programs)
                if events:assert len(programs)==1+int(train)
                print('EDGE',tag,[e['rewritten']for e in events],mem['peak'],mem['end'],max(errors),flush=True)
                save(root/(tag+'.json'),z['cases'][tag])
    save(root/'result.json',z)
if __name__=='__main__':run(Path(sys.argv[1]))
