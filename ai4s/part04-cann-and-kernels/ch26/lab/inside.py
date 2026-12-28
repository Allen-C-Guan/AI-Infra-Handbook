"""Fixed, single-sample callback for GE-owned inputs. Eager callers must use the managed bridge."""
from trials import *
from direct import entry
from unittest.mock import patch
import ctypes as c

# No raw device metadata arguments. This graph specialization is valid only for the declared offsets.
frozen=boundaries('skew')
lib.define('graph_page(Tensor x) -> Tensor')
lib.define('graph_pull(Tensor g) -> Tensor')
page=t.ops.recv26.graph_page.default
read=t.ops.recv26.graph_pull.default
@t.library.register_fake('recv26::graph_page')
def page_meta(x):
    t._check(compact(x,E)==1)
    return x.new_empty(N,F)
@t.library.register_fake('recv26::graph_pull')
def back_meta(g):
    t._check(compact(g,N)==1)
    return g.new_empty(E,F)
def adj(ctx,g):return read(g.contiguous())
def rev(ctx,h):return page(h.contiguous())
t.library.register_autograd('recv26::graph_page',adj)
t.library.register_autograd('recv26::graph_pull',rev)
def main(root,dev,wait,seed):
    assert dev!='cpu'
    import torch_npu
    sys.path.insert(0,str(Path(torch_npu.__file__).parent/'dynamo'))
    import torchair as air
    from torchair._ge_concrete_graph.fx2ge_converter import GeConcreteGraph as G
    original=G.compile
    binary=entry(sys.argv[3])
    launches=[];ge=[]
    def execute(x,transpose=False):
        from ge.custom_op import get_execute_ctx
        ctx=get_execute_ctx()
        if ctx is None:raise RuntimeError('requires GE-owned storage and stream')
        address=ctx.get_stream()
        if not address or address!=t.npu.current_stream().npu_stream:raise RuntimeError('unexpected stream')
        if x.device.type!='npu'or x.device.index!=0 or compact(x,N if transpose else E)!=1:
            raise ValueError('requires one ND sample')
        if torch_npu.get_npu_format(x)!=2 or x.data_ptr()%32:raise ValueError('format or alignment')
        # GE supplies the input and owns its lifetime. No scratch or side stream.
        y=x.new_empty(E if transpose else N,F)
        stage=c.c_int()
        status=binary(address,x.data_ptr(),y.data_ptr(),y.data_ptr(),word(frozen),1,5,-1,0,1,
                      3 if transpose else 0,c.byref(stage))
        if status:raise RuntimeError(f'callback stage {stage.value} failed {status}')
        launches.append([stage.value,list(x.shape),list(y.shape)])
        return y
    lib.impl('graph_page',execute,'PrivateUse1')
    lib.impl('graph_pull',lambda g:execute(g,True),'PrivateUse1')
    def collect(obj,*a,**kw):
        if not obj._is_compiled:ge.append([[o.name,o.type,list(o.input)]for o in obj.graph.op])
        return original(obj,*a,**kw)
    compiled=t.compile(lambda x:page(x),fullgraph=True,dynamic=False,backend=air.get_npu_backend())
    answers=[]
    with patch.object(G,'compile',collect):
        for v in (0,51,27):
            data,gold=fill(dev,'skew',1,v)
            fn=jobs(dict(compiled=compiled),data)['train']['compiled']
            try:values,clock=timed(fn,wait)
            except RuntimeError as exc:
                return dict(failure=type(exc).__name__,reason=str(exc)[:460],programs=ge,launches=launches)
            verify(values,gold)
            answers.append(dict(submissions=len(launches),input=digest(data[0]),results=[digest(a)for a in values],cost=clock))
            print('verified',v,launches,flush=True)
    costs=timing(dict(compiled=fn),wait,seed,19)
    events=profile(dict(compiled=fn),root/'trace',3,seed)
    return dict(cases=answers,programs=ge,launches=launches,clock=costs,events=events,ptr=frozen)
if __name__=='__main__':serial(main)
