"""Trace the unmodified CPU Inductor backend, without replacing its partitioner."""
from subject import *
import ast
from torch._inductor import config
from torch._dynamo.backends.registry import lookup_backend

def evidence(f):
    s=canon(f.read_text())
    wrapper=s[s.index('def call(self, args)'):].split('def benchmark_compiled_module')[0]
    calls=[]
    for v in ast.walk(ast.parse(wrapper)):
        if isinstance(v,ast.Call):
            name=ast.unparse(v.func)
            if name.startswith(('cpp_fused_','extern_kernels.','torch.ops.aten.')):
                calls.append([v.lineno,name,wrapper.splitlines()[v.lineno-1].strip()])
    get=lambda name:canon((f.parent/name).read_text())
    return dict(phase='backward'if '_backward_'in f.parent.name else 'forward',wrapper=wrapper,
        calls=sorted(calls),before=get('fx_graph_readable.py'),after=get('fx_graph_transformed.py'),
        kernels=re.findall(r'extern "C".*?void\s+kernel\(.*?\n\}',s,re.S))
def run(name,root,count):
    t._dynamo.reset()
    dest=root/(name+str(count))
    z=dict(graphs=[],attempts=[],programs=[])
    def backend(gm,args):
        z['graphs'].append(graph(gm))
        return lookup_backend('inductor')(gm,args)
    fn=t.compile(FN[name],backend=backend,fullgraph=True,dynamic=False)
    def step(key):
        inputs=fixture(key) if count==3 else build(4,count,2)
        if key not in ('short','wrong'):check(*inputs,4)
        else:assert name=='dual'and count==3
        x,i,n=inputs;x.requires_grad_()
        r=dict(key=key,ref=reference(*inputs))
        with t.profiler.profile(activities=[t.profiler.ProfilerActivity.CPU])as prof:
            try:
                r['stage']='forward'
                with t.profiler.record_function('job14/fw'):loss=fn(x,i,n)
                r['stage']='backward'
                with t.profiler.record_function('job14/bw'):loss.backward()
                r['stage']='done'
            except Exception as e:r['error']=error(e)
        r['events']=[[e.name,e.cpu_parent.name if e.cpu_parent else None] for e in prof.events()
                 if e.name.startswith(('graph_','aten::','## Call CompiledFxGraph','Torch-Compiled Region','job14/'))]
        if r['stage']!='forward':r['loss']=loss.item()
        if r['stage']=='done':r['dx']=x.grad.tolist()
        return r
    with config.patch({'trace.enabled':True,'trace.debug_dir':str(dest),
        'cpp.enable_kernel_profile':True,'fx_graph_cache':False}):
        w=step('tail')
        assert w['stage']=='done',w.get('error')
        for key in (['tail','last','wrong','short'] if name=='dual' and count==3 else ['tail']):
            r=step(key);z['attempts'].append(r)
            if key in ('tail','last'):assert r['dx']==r['ref']['dx']and r['loss']==r['ref']['loss']
    for f in sorted(dest.rglob('output_code.py'),key=lambda p:int(p.parent.name.split('.')[-1])):
        z['programs'].append(evidence(f))
    print(name,count,[r['stage']for r in z['attempts']],[[c[1][:55]for c in p['calls']]for p in z['programs']],flush=True)
    return z
def main(dest):
    t.set_num_threads(1)
    dest=dest.resolve();dest.mkdir()
    os.environ['TORCHINDUCTOR_CACHE_DIR']=str(dest/'cache')
    out={fn+str(e):run(fn,dest,e)for fn,e in [('dual',3),('dual',5),('direct',3),('segmented',3)]}
    dump(dest/'result.json',out)
if __name__=='__main__':main(Path(sys.argv[1]))
