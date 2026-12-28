"""Get actual CPU programs and post-compilation execution events in fresh caches."""
import re,os,sys,ast
from pathlib import Path
import torch as t
from torch._inductor import config
from torch._dynamo.backends.registry import lookup_backend
from fields import (store,digest,recap,flat,mesh_args,mesh,reference,roll,ring_args,ring_reference,
                    spectrum,spectrum_args,spectrum_reference,adaptive,pin_args,physics,physics_reference)
from recorder import Observe,stable

def names(text):
    # Individual members of a fused group also print as SchedulerNode.
    # They are listed under a .snodes[i] line. Count the group once.
    lines=text.splitlines()
    return [s.split('(')[0]for i,s in enumerate(lines)
        if re.match(r'^op\d+(?:_op\d+)*: \w+',s)and not(i and '.snodes[' in lines[i-1])]
def evidence(folder):
    def get(filename):
        path=folder/filename
        return stable(path.read_text()) if path.exists() else ''
    before,after=[get('ir_'+stage+'_fusion.txt')for stage in ('pre','post')]
    text=get('output_code.py')
    if 'def call(self, args)' in text:
        wrapper=text[text.index('def call(self, args)'):].split('def benchmark_compiled_module')[0]
    else:wrapper=''
    labels=('cpp_fused_','extern_kernels.','torch.ops.aten.')
    calls=[]
    for node in ast.walk(ast.parse(wrapper)):
        if isinstance(node,ast.Call) and ast.unparse(node.func).startswith(labels):
            calls.append([node.lineno,ast.unparse(node.func),wrapper.splitlines()[node.lineno-1].strip()])
    calls.sort()
    alloc=[s.strip() for s in wrapper.splitlines()if 'empty_strided_cpu(' in s]
    body=re.findall(r'extern "C".*?void\s+kernel\(.*?\n\}',text,re.S)
    # Compare only generated kernel source, except diagnostic profiler lines.
    normalized=['\n'.join(s for s in v.splitlines() if 'RAIIAtenRecordFunctionHandle' not in s)for v in body]
    role=next(m for m in ('backward','forward','inference') if '_'+m+'_' in folder.name)
    return dict(role=role,fx=get('fx_graph_readable.py'),transformed=get('fx_graph_transformed.py'),
                pre=before,post=after,pre_groups=names(before),post_groups=names(after),wrapper=wrapper,
                calls=calls,allocated=alloc,kernels=body,math_sha=[digest(v)for v in normalized])
def backend():
    return Observe(lookup_backend('inductor'))
def event_summary(prof):
    return [[e.name,e.cpu_parent.name if e.cpu_parent else None] for e in prof.events()
            if e.name.startswith(('graph_','aten::','## Call CompiledFxGraph','Torch-Compiled Region','run12/'))]
def invoke(key,root,fn,args,full=True,variants=None,back=False):
    t._dynamo.reset()
    loc=root/key
    spy=backend()
    job=t.compile(fn,backend=spy,fullgraph=full,dynamic=False)
    def run(params):
        v=job(*params)
        if back:return v,t.autograd.grad(v,params[1])[0]
        return v
    variants=variants or []
    with config.patch({'trace.enabled':True,'trace.debug_dir':str(loc),
          'cpp.enable_kernel_profile':True,'fx_graph_cache':False}):
        first=run(args)
        out=[];executions=[]
        for i,inputs in enumerate([args]+variants,1):
            spy.request=i
            got=run(inputs)
            out.append(recap(got))
            executions.append(len(spy.graphs))
        assert flat(first)==out[0]['values']
        spy.request=len(out)+1
        with t.profiler.profile(activities=[t.profiler.ProfilerActivity.CPU],record_shapes=True)as p:
            with t.profiler.record_function('run12/'+key):
                result=run(args)
        assert flat(result)==out[0]['values']
    paths=sorted(loc.rglob('output_code.py'),key=lambda p:int(p.parent.name.split('.')[-1]))
    programs=[evidence(f.parent)for f in paths]
    print(key,[len(z['ops'])for z in spy.graphs],
          [(v['pre_groups'],v['post_groups'],len(v['kernels']))for v in programs],flush=True)
    return dict(inputs=[recap(s)for s in [args]+variants],graphs=spy.graphs,calls=spy.calls,
         outputs=out,capture_count=executions,programs=programs,events=event_summary(p))
def group(key,root):
    args=mesh_args()
    if key in ('implicit','explicit','deliver','gaps'):
        fn=lambda x,i,j,w:mesh(x,i,j,w,expand=key=='explicit',keep=key=='deliver')
        args=mesh_args(gaps=key=='gaps')
        routed=mesh_args(gaps=key=='gaps');routed[2][1]=4
        v=invoke(key,root,fn,args,variants=[routed])
        for got,w in zip(v['outputs'],(args,routed)):
            expect=reference(w)
            assert got['values']==(list(expect) if key=='deliver'else expect[0])
        return v
    if key in ('last','history'):
        v=invoke(key,root,lambda x,w:roll(x,w,key=='history'),ring_args())
        hist=ring_reference()
        assert v['outputs'][0]['values']==(hist[-1]if key=='last'else [hist[-1],hist])
        return v
    if key=='stop':
        args=[(*ring_args(),t.tensor(z))for z in (.5,1.5,.5)]
        v=invoke(key,root,adaptive,args[0],full=False,variants=args[1:])
        hist=ring_reference()
        assert [z['values']for z in v['outputs']]==[hist[1],hist[0],hist[1]]
        return v
    if key=='pin':
        x,p=pin_args()
        v=invoke(key,root,physics,(x,p.requires_grad_()),back=True,variants=[(x,t.tensor([-.5,1.],requires_grad=True))])
        for result,sample in zip(v['outputs'],v['inputs']):
            expected=physics_reference(x,t.tensor(sample['values'][1]))
            assert result['values']==[expected['loss'],expected['gradient']]
        return v
    if key.startswith('fft'):
        n=int(key[3:])
        v=invoke(key,root,spectrum,spectrum_args(n))
        t.testing.assert_close(t.tensor(v['outputs'][0]['values']),t.tensor(spectrum_reference(n)),rtol=2e-5,atol=2e-5)
        return v
    raise KeyError(key)

def main(root,keys):
    root=root.resolve()
    root.mkdir()
    t.set_num_threads(1)
    os.environ['TORCHINDUCTOR_CACHE_DIR']=str(root/'cache')
    data={k:group(k,root)for k in keys}
    store(root/'record.json',data)
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2:])
