"""Two forward regions, one leaf hook, and a distinct capture of the engine traversal."""
from subject import *
import contextlib
from torch._dynamo import compiled_autograd as ca
from torch._dynamo.backends.common import aot_autograd
from torch._functorch.aot_autograd import make_boxed_func
from torch._functorch.partitioners import default_partition
def gather(x,i,n):
    return x.new_zeros((len(n),x.shape[1])).index_add(0,i,x)
def loss(y):return y.square().sum()
def scale(g):return g*.5
def run(use_aot,observe,hook):
    t._dynamo.reset()
    ca.reset()
    d=dict(region={},back=[],order=[],runs=[])
    def compile_region(fn):
        if not use_aot:return fn
        z=d['region'][fn.__name__]={}
        def cc(tag):
            def record(g,inputs):
                z[tag]=graph(g)
                d['order'].append(fn.__name__+' read '+tag)
                def exe(*args):
                    d['order'].append(fn.__name__+' ran '+tag)
                    return g.forward(*args)
                return make_boxed_func(exe)
            return record
        def part(g,*args,**kw):
            z['joint']=graph(g)
            return default_partition(g,*args,**kw)
        return t.compile(fn,backend=aot_autograd(fw_compiler=cc('fw'),bw_compiler=cc('bw'),partition_fn=part),
                         fullgraph=True,dynamic=False)
    def engine(g):
        d['back'].append(graph(g))
        d['order'].append('received runtime backward')
        def execute(*args,**kwargs):
            d['order'].append('ran runtime backward')
            return g.forward(*args,**kwargs)
        return execute
    try:
        with ca._enable(engine,dynamic=False)if observe else contextlib.nullcontext():
            a=compile_region(gather);b=compile_region(loss)
            for tag in ('tail','last'):
                x,i,n=fixture(tag);check(x,i,n,4);x.requires_grad_()
                if hook:x.register_hook(scale)
                y=b(a(x,i,n));d['order'].append('backward')
                y.backward()
                ref=reference(x,i,n)
                expected=t.tensor(ref['dx'])*(.5 if hook else 1)
                assert y.item()==ref['loss'] and x.grad.equal(expected)
                d['runs'].append([y.item(),x.grad.tolist()])
    except Exception as e:d['error']=error(e)
    return d
def main(path):
    out={}
    for fn in (False,True):
        for obs in (False,True):
            for hook in (False,True):
                key=f'{int(fn)}{int(obs)}{int(hook)}'
                z=out[key]=run(fn,obs,hook)
                print(key,len(z['runs']),len(z['back']),z.get('error',{}).get('reason','')[:130],flush=True)
    dump(path,out)
if __name__=='__main__':main(sys.argv[1])
