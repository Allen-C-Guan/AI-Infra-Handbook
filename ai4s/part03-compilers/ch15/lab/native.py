"""Follow each FX region down to the generated CPU program and its executed call."""
from specimen import *
from torch._inductor import config
from torch._dynamo.backends.registry import lookup_backend
def read_program(f):
    txt=f.read_text();wrap=txt[txt.index('def call(self, args)'):].split('def benchmark_compiled_module')[0]
    bodies=re.findall(r'extern "C".*?void\s+kernel\(.*?\n\}',txt,re.S)
    m=['\n'.join(line for line in s.splitlines() if 'RAIIAtenRecordFunctionHandle'not in line)for s in bodies]
    return dict(wrapper=wrap,kernels=bodies,hashes=[hashlib.sha256(s.encode()).hexdigest()for s in m],
        alloc=[v.strip()for v in wrap.splitlines()if 'empty_strided_cpu(' in v],
        calls=[v.strip()for v in wrap.splitlines()if v.strip().startswith('cpp_fused_')])
def trial(src,dest,k):
    t._dynamo.reset()
    xs=inputs(src)
    prepare(k,xs)
    if k=='locked':
        for p,_,_ in xs:t._dynamo.mark_static(p,1)
    z=dict(received=[],programs=[],events=[])
    def compiler(gm,items):
        z['received'].append(graph(gm))
        return lookup_backend('inductor')(gm,items)
    fn=make('dynamic'if k=='locked'else k,compiler)
    with config.patch({'trace.enabled':True,'trace.debug_dir':str(dest),
        'cpp.enable_kernel_profile':True,'fx_graph_cache':False}):
        for j in (0,1,2):
            compatible(call(fn,k,xs[j]),reference(xs[j])[0])
        for j in (0,1,2):
            with t.profiler.profile(activities=[t.profiler.ProfilerActivity.CPU])as p:
                y=call(fn,k,xs[j])
            diff=compatible(y,reference(xs[j])[0])
            z['events'].append(dict(index=j,error=diff,labels=[[e.name,e.cpu_parent.name if e.cpu_parent else None]
                 for e in p.events()if e.name.startswith(('graph_','aten::','## Call CompiledFxGraph','Torch-Compiled Region'))]))
    files=sorted(dest.rglob('output_code.py'),key=lambda f:int(f.parent.name.split('.')[-1]))
    z['programs']=list(map(read_program,files))
    print(k,len(z['received']),[(v['hashes'][0][:9],len(v['alloc']))for v in z['programs']],flush=True)
    return z
def main(src,dest):
    dest=dest.resolve();dest.mkdir()
    t.set_num_threads(1)
    os.environ['TORCHINDUCTOR_CACHE_DIR']=str(dest/'cache')
    z={k:trial(src,dest/k,k)for k in ('static','auto','dynamic','marked','locked','bucket')}
    dump(dest/'result.json',z)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
