"""Record actual training backend transitions. No timing conclusions from diagnostic hooks."""
from program import *
from unittest.mock import patch
from contextlib import ExitStack

def initialize():
    import torch_npu
    if t.npu.device_count()!=1:raise RuntimeError("select a single assigned card")
    t.npu.set_device(0)
    sys.path.insert(0,str(Path(torch_npu.__file__).parent/'dynamo'))
    import torchair
    return torchair,torch_npu
def failure(e):
    return dict(kind=type(e).__name__,text=canon(e).split('Set TORCHDYNAMO_VERBOSE')[0][:800].rstrip())
def trial(air,key,name,train):
    from torchair import npu_fx_compiler as compiler
    from torchair._ge_concrete_graph.fx2ge_converter import GeConcreteGraph as G
    t._dynamo.reset()
    r=dict(stages=[],order=[],train=train,name=name)
    cfg=compiler.CompilerConfig()
    assert not cfg.debug.run_eagerly
    backend=air.get_npu_backend(compiler_config=cfg)
    args,w,ref=setup(name,'npu:0',train)
    r['inputs']=list(map(describe,args))
    def received(g,inputs):
        r['dynamo']=record(g)
        r['order'].append('dynamo')
        return backend(g,inputs)
    def geops(self):
        return [[op.name,op.type,list(op.input)]for op in self.graph.op]
    def entering(fn,self,g,inputs,*a,**kw):
        r['stages'].append(dict(entry=record(g),inputs=list(map(describe,inputs)),visits=[]))
        r['order'].append('convert')
        return fn(self,g,inputs,*a,**kw)
    def visit(fn,self,target,args,kwargs,meta_outputs):
        v=dict(target=str(target))
        z=r['stages'][-1]
        z['visits'].append(v)
        start=len(self.graph.op)
        if 'index_add' in str(target)or 'scatter_add'in str(target):
            v['inputs']=[i.tensor if hasattr(i,'tensor')else str(i)for i in args]
            v['meta']=describe(meta_outputs)
        try:y=fn(self,target,args,kwargs,meta_outputs)
        except Exception as e:
            v['error']=failure(e);raise
        v['new']=[op.type for op in self.graph.op[start:]]
        return y
    def optimize(fn,self,*a,**kw):
        z=r['stages'][-1]
        z['before']=geops(self)
        value=fn(self,*a,**kw)
        z['after']=geops(self)
        return value
    def commit(fn,self,*a,**kw):
        if not self._is_compiled:
            r['stages'][-1]['submitted']=geops(self)
            r['order'].append('compile')
        return fn(self,*a,**kw)
    def enter(fn,self,*a,**kw):
        y=fn(self,*a,**kw)
        r['order'].append('returned')
        return y
    def hook(owner,method,observe):
        origin=getattr(owner,method)
        def track(*args,**kw):return observe(origin,*args,**kw)
        stack.enter_context(patch.object(owner,method,track))
    with ExitStack()as stack:
        hook(compiler._NpuFxCompiler,'_get_compiled_gm',entering)
        hook(G,'parse_node',visit)
        hook(G,'optimize_graph_without_runtime',optimize)
        hook(G,'compile',commit)
        hook(G,'__call__',enter)
        f=t.compile(function(name),backend=received,fullgraph=True,dynamic=False)
        try:
            out=execute(f,name,args,w,train);t.npu.synchronize()
        except Exception as e:r['failure']=failure(e)
        else:
            r['answers']=[result(out,args,ref)]
            if name in SPARSE:
                args,w,ref=setup(name,'npu:0',train,True)
                out=execute(f,name,args,w,train);t.npu.synchronize()
                r['answers'].append(result(out,args,ref))
    return r
def main(folder,keys):
    folder.mkdir()
    air,npu=initialize()
    from torchair import npu_fx_compiler as compiler
    from torchair._ge_concrete_graph import fx2ge_converter as ge
    from torchair._ge_concrete_graph.ge_converter.aten import index_add,roll,index_select
    z=dict(machine=t.npu.get_device_name(0),torch=t.__version__,ext=npu.__version__,
           rev=npu.version.git_version,files={m.__name__:sha(Path(m.__file__).read_bytes())for m in (ge,compiler,index_add,roll,index_select)},cases={})
    for key in keys:
        name=key.split('-')[0]
        r=z['cases'][key]=trial(air,key,name,key.endswith('-train')or name in ('objective','split_loss'))
        dump(folder/(key+'.json'),r)
        print('CASE',key,len(r['stages']),[len(q.get('submitted',[])) for q in r['stages']],r.get('failure',{}).get('text','pass')[:230].replace('\n',' '),flush=True)
    dump(folder/'result.json',z)
if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2:]or NAMES+[n+'-train'for n in ('direct64','direct32','zero64','slots64','broadcast64')])
