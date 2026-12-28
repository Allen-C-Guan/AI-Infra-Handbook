"""Test only the C++ GE definition. Fresh process; never reuse an emitter after a failed launch."""
from trials import *
from unittest.mock import patch
import tempfile
def main(root,dev,wait,seed):
    assert dev!='cpu'
    import torch_npu
    sys.path.insert(0,str(Path(torch_npu.__file__).parent/'dynamo'))
    import torchair as air
    from torchair._ge_concrete_graph.fx2ge_converter import GeConcreteGraph as G
    from torchair._ge_concrete_graph.custom_op_codegen_common import determine_callback_path
    original=G.compile
    lib=Path(sys.argv[3]).resolve()/'ge_bridge.so'
    t.ops.load_library(str(lib))
    page=t.ops.recv26graph.page.default
    adj=t.ops.recv26graph.adj.default
    @t.library.register_fake('recv26graph::page')
    def meta(x):
        t._check(compact(x,E)==1)
        return x.new_empty((N,F))
    @t.library.register_fake('recv26graph::adj')
    def back_meta(g):
        t._check(compact(g,N)==1)
        return g.new_empty((E,F))
    t.library.register_autograd('recv26graph::page',lambda ctx,g:adj(g.contiguous()))
    t.library.register_autograd('recv26graph::adj',lambda ctx,h:page(h.contiguous()))
    paths=[determine_callback_path(v)for v in (page,adj)]
    print('paths',paths,flush=True)
    assert paths==['cpp','cpp']
    assert word(boundaries('skew'))==0x8c8a892808030100
    ge=[]
    def collect(obj,*a,**kw):
        if not obj._is_compiled:ge.append([[o.name,o.type,list(o.input)]for o in obj.graph.op])
        return original(obj,*a,**kw)
    # Two static graphs. Autograd connects the two explicitly; this does not use AOT to emit a backward graph.
    front_graph=t.compile(lambda x:page(x),fullgraph=True,dynamic=False,backend=air.get_npu_backend())
    back_graph=t.compile(lambda x:adj(x),fullgraph=True,dynamic=False,backend=air.get_npu_backend())
    class Route(t.autograd.Function):
        @staticmethod
        def forward(ctx,x):return front_graph(x)
        @staticmethod
        def backward(ctx,g):
            if t.is_grad_enabled():raise RuntimeError('GE pair validated for a first backward only')
            return back_graph(g.contiguous())
    program=Route.apply
    answers=[]
    with patch.object(G,'compile',collect):
        for v in (0,51,27):
            data,gold=fill(dev,'skew',1,v)
            fn=jobs(dict(compiled=program),data)['train']['compiled']
            x=data[0].detach().requires_grad_()
            y,front=timed(lambda:program(x),wait)
            verify(y,gold)
            print('actual forward',v,flush=True)
            dx,back=timed(lambda:t.autograd.grad(y,x,data[2])[0],wait)
            values=(y,dx);clock=[front,back]
            verify(values,gold)
            answers.append(dict(input=digest(data[0]),results=[digest(a)for a in values],cost=clock))
            print('verified',v,flush=True)
    costs=timing(dict(compiled=fn),wait,seed,19)
    info=profile(dict(compiled=fn),root/'trace',3,seed)
    generated={}
    for path in Path(tempfile.gettempdir()).glob('torchair_custom_op_cpp_pid'+str(os.getpid())+'_*/op_cpp_graph*.cpp'):
        code=path.read_text()
        generated[path.name]=dict(sha=sha(code.encode()),evidence=[s.strip()for s in code.splitlines()
            if any(k in s for k in ['.SetDimNum(', 'callBoxed(', 'getStreamFromExternal(', 'MemcpyAsync(', 'MallocOutputTensor('])])
    return dict(cases=answers,programs=ge,paths=paths,clock=costs,events=info,generated=generated,binary=sha(lib.read_bytes()))
if __name__=='__main__':serial(main)
