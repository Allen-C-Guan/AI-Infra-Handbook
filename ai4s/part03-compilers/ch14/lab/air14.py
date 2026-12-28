"""Probe the installed TorchAir training backend. Use only a free, assigned device and valid inputs."""
from subject import *
from unittest.mock import patch
from contextlib import ExitStack
def trial(name,dev,tair,compiler,ge):
    t._dynamo.reset()
    result=dict(steps=[],stages=[],attempts=[])
    cfg=compiler.CompilerConfig()
    backend=tair.get_npu_backend(compiler_config=cfg)
    assert not cfg.debug.run_eagerly
    result['mode']=str(cfg.mode.value)
    result['partition']=compiler._get_partition_fn(cfg).__name__
    def backend_view(gm,inputs):
        result['dynamo']=graph(gm)
        result['steps'].append('received')
        return backend(gm,inputs)
    def observe(owner,key,action):
        original=getattr(owner,key)
        def wrapped(*args,**kw):return action(original,*args,**kw)
        stack.enter_context(patch.object(owner,key,wrapped))
    def split(fn,g,*args,**kw):
        result['joint']=graph(g)
        a,b=fn(g,*args,**kw)
        result.update(forward=graph(a),backward=graph(b))
        result['steps'].append('split')
        return a,b
    def fx(fn,self,gm,inputs,*a,**kw):
        result['stages'].append(dict(entry=graph(gm),inputs=list(map(meta,inputs))))
        result['steps'].append('convert')
        return fn(self,gm,inputs,*a,**kw)
    def entities(self):
        return [[n.name,n.type,list(n.input)] for n in self.graph.op]
    def convert(fn,self,target,args,kwargs,meta_outputs):
        r=result['stages'][-1]
        start=len(self.graph.op)
        node=dict(target=str(target))
        r.setdefault('translations',[]).append(node)
        try:value=fn(self,target,args,kwargs,meta_outputs)
        except Exception as e:
            node['failure']=error(e)
            raise
        node['ge']=[n.type for n in self.graph.op[start:]]
        return value
    def optimize(fn,self,*a,**kw):
        r=result['stages'][-1]
        r['before']=entities(self)
        v=fn(self,*a,**kw)
        r['after']=entities(self)
        return v
    def launch(fn,self,*a,**kw):
        gs=result['stages']
        if not self._is_compiled:
            gs[-1]['submitted']=entities(self)
            result['steps'].append('ge_compile')
        return fn(self,*a,**kw)
    with ExitStack()as stack:
        observe(compiler,'default_partition',split)
        observe(compiler._NpuFxCompiler,'_get_compiled_gm',fx)
        observe(ge.GeConcreteGraph,'parse_node',convert)
        observe(ge.GeConcreteGraph,'optimize_graph_without_runtime',optimize)
        observe(ge.GeConcreteGraph,'compile',launch)
        op=t.compile(FN[name],backend=backend_view,fullgraph=True,dynamic=False)
        for key in ('tail','last'):
            inp=fixture(key);check(*inp,4)
            ref=reference(*inp)
            x,i,n=[z.to(dev)for z in inp];x.requires_grad_()
            r=dict(key=key)
            result['attempts'].append(r)
            try:
                r['stage']='forward'
                result['steps'].append('enter_forward')
                y=op(x,i,n)
                t.npu.synchronize()
                r['loss']=y.item();result['steps'].append('end_forward')
                r['stage']='backward';result['steps'].append('enter_backward')
                y.backward()
                t.npu.synchronize()
                r['dx']=x.grad.cpu().tolist();result['steps'].append('end_backward')
                r['stage']='audit'
                assert r['loss']==ref['loss'] and r['dx']==ref['dx']
                r['stage']='pass'
            except Exception as e:r['error']=error(e);break
    return result
def main(dest,names):
    import torch_npu
    assert t.npu.device_count()==1,'expose a single assigned NPU'
    t.npu.set_device(0)
    sys.path.insert(0,str(Path(torch_npu.__file__).parent/'dynamo'))
    import torchair as tair
    from torchair import npu_fx_compiler as compiler
    from torchair._ge_concrete_graph import fx2ge_converter as ge
    hashes={Path(m.__file__).name:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in (compiler,ge)}
    out=dict(torch=t.__version__,torch_npu=torch_npu.__version__,device=t.npu.get_device_name(0),
      torch_sha=t.version.git_version,npu_sha=torch_npu.version.git_version,files=hashes)
    dest.mkdir()
    for name in names:
        r=trial(name,'npu:0',tair,compiler,ge)
        dump(dest/(name+'.json'),r)
        print('RESULT',name,r['steps'],str(r['attempts'])[:350],flush=True)
        out[name]=r
    dump(dest/'all.json',out)
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2:]or ('direct','dual','segmented','inplace'))
