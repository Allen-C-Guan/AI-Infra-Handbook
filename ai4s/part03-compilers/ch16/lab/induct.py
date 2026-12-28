"""Observe Python lowering calls, compiler snapshots, generated allocations, actual CPU execution and memory."""
from program import *
from torch._inductor import config
from torch._dynamo.backends.registry import lookup_backend
from collections import Counter
import ast,gc
def normalize(x):
    return re.sub(r'(?:/?[\w.-]+/)+([\w.-]+\.py)',r'\1',str(x))
def evidence(f):
    get=lambda name:normalize((f.parent/name).read_text())
    code=get('output_code.py')
    start=code.index('def call(self, args)')
    wrapper=code[start:].split('def benchmark_compiled_module')[0]
    body=re.findall(r'extern "C".*?void\s+kernel\(.*?\n\}',code,re.S)
    lines=[[n,s.strip()]for n,s in enumerate(wrapper.splitlines(),1)
           if 'empty_strided_cpu(' in s or 'reinterpret_tensor(' in s or 'return (' in s]
    calls=[]
    for op in ast.walk(ast.parse(wrapper)):
        if isinstance(op,ast.Call)and ast.unparse(op.func).startswith(('cpp_fused_','torch.ops.aten.','extern_kernels.')):
            calls.append([op.lineno,ast.unparse(op.func)])
    pre,post=get('ir_pre_fusion.txt'),get('ir_post_fusion.txt')
    def groups(txt):
        rows=txt.splitlines()
        return [x.split(':')[0]for i,x in enumerate(rows) if re.match(r'^op\d+(?:_op\d+)*: \w+',x)
            and not (i and '.snodes['in rows[i-1])]
    return dict(role=next(s for s in ('inference','forward','backward')if '_'+s+'_'in f.parent.name),
         before=get('fx_graph_readable.py'),after=get('fx_graph_transformed.py'),pre=pre,post=post,
         pre_groups=groups(pre),post_groups=groups(post),calls=sorted(calls),wrapper=wrapper,
         lines=lines,kernels=body,loops=[len(re.findall(r'\bfor\s*\(',s))for s in body])
def run(name,key,train,root):
    t._dynamo.reset()
    dest=root/key
    args,w,ref=setup(name,train=train)
    out=dict(name=name,train=train,inputs=list(map(describe,args)),fx=[],log=[],paths=[],executions=[])
    def observe(gm,values):
        out['log'].append('receive')
        out['fx'].append(record(gm))
        f=lookup_backend('inductor')(gm,values)
        def apply(*args):
            out['log'].append('forward')
            return f(*args)
        return apply
    def invoke(fn):return execute(fn,name,args,w,train)
    fn=t.compile(function(name),backend=observe,fullgraph=True,dynamic=False)
    paths={'graph.py':{'run_node','call_function','codegen','compile_to_module'},
        'lowering.py':{'index_put','index_put_','index_put_impl_','index_put_fallback','index','index_impl',
            'index_impl_helper','_unsafe_index','scatter_add','scatter_add_','scatter_reduce_','scatter_fallback',
            'cat','sum_','gather','roll','clone'},
        'cpp.py':{'codegen_node','finalize_kernel','codegen_group','call_kernel','flush'},
        'scheduler.py':{'__call__','_init','compute_dependencies','fuse_nodes','fuse_nodes_once','can_fuse','codegen'},
        'decompositions.py':{'_index_add','index_add','index_add_','index_select'}}
    def spy(frame,event,ret):
        if event not in ('call','return'):return
        co=frame.f_code
        name=co.co_name
        if name not in selected:return
        f=co.co_filename
        file=f.rsplit('/',1)[-1]
        if name not in paths.get(file,()) or not('/torch/_inductor/'in f or '/torch/_decomp/'in f):return
        if name=='__call__' and 'WhyNoFuse'not in co.co_qualname:return
        if event=='return'and name not in ('can_fuse','scatter_fallback'):return
        item=[file,name,co.co_firstlineno,event]
        if name=='__call__':
            nf=frame.f_locals['self']
            item.extend([nf.name1,nf.name2,frame.f_locals.get('reason')])
        if name=='can_fuse':
            for k in ('node1','node2'):
                v=frame.f_locals.get(k)
                item.append(v.get_name()if v is not None else None)
        if name=='call_function':
            item.append(str(frame.f_locals.get('target')))
        if event=='return':item.append(bool(ret) if isinstance(ret,(bool,type(None)))else type(ret).__name__)
        out['paths'].append(item)
    selected=set.union(*paths.values())
    with config.patch({'trace.enabled':True,'trace.debug_dir':str(dest),'cpp.enable_kernel_profile':True,'fx_graph_cache':False}):
        prev=sys.getprofile()
        try:
            sys.setprofile(spy)
            value=invoke(fn)
        finally:sys.setprofile(prev)
        out['answers']=result(value,args,ref);del value
        if name in SPARSE:
            alt,weight,gold=setup(name,train=train,shuffled=True)
            out['changed']=result(execute(fn,name,alt,weight,train),alt,gold)
        gc.collect()
        with t.profiler.profile(activities=[t.profiler.ProfilerActivity.CPU],profile_memory=True)as prof:
            with t.profiler.record_function('chapter16/'+key):
                value=invoke(fn)
        assert result(value,args,ref)==out['answers']
        out['executions']=[[v.name,v.cpu_parent.name if v.cpu_parent else None] for v in prof.events()
                if v.name.startswith(('aten::','graph_','Torch-Compiled Region','## Call CompiledFxGraph','CompiledFunction'))]
        events=prof.profiler.kineto_results.events()
        scope,=[v for v in events if v.name()=='chapter16/'+key]
        delta=[e.nbytes()for e in sorted(events,key=lambda v:v.start_ns())if e.name()=='[memory]'and scope.start_ns()<=e.start_ns()<=scope.end_ns()]
        live=peak=0
        for inc in delta:live+=inc;peak=max(peak,live)
        out['memory']=dict(delta=delta,end=live,high=peak)
    fs=sorted(dest.rglob('output_code.py'),key=lambda p:int(p.parent.name.split('.')[-1]))
    out['programs']=[evidence(f)for f in fs]
    print('CASE',key,len(out['fx']),[(p['role'],len(p['pre_groups']),len(p['post_groups']),len(p['calls']),p['loops'])for p in out['programs']],
          dict(Counter(c[1]for c in out['paths']if c[0]=='lowering.py'and c[3]=='call')),out['memory']['high'],flush=True)
    return out
def main(folder,keys):
    folder.mkdir();t.set_num_threads(1)
    os.environ['TORCHINDUCTOR_CACHE_DIR']=str(folder/'cache')
    data=dict(torch=t.__version__,rev=t.version.git_version,cases={})
    for key in keys:
        n=key.split('-')[0]
        r=data['cases'][key]=run(n,key,key.endswith('-train')or n in ('objective','split_loss'),folder)
        dump(folder/(key+'.json'),r)
    dump(folder/'result.json',data)
if __name__=='__main__':
    main(Path(sys.argv[1]).resolve(),sys.argv[2:]or SPARSE+['ring','history','objective','direct64-train','slots64-train','broadcast64-train'])
