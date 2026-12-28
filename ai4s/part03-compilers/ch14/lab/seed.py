"""Single program, two backward seeds. Observe the task outside the GE models."""
from subject import *
from extension import setup
from extract import trace

def run(dest):
    air=setup()
    from torchair._ge_concrete_graph.fx2ge_converter import GeConcreteGraph
    import torch_npu
    from unittest.mock import patch
    dest.mkdir()
    inputs=fixture()
    check(*inputs,4)
    x,i,n=[v.to('npu:0')for v in inputs];x.requires_grad_()
    op=t.compile(direct,backend=air.get_npu_backend(),fullgraph=True,dynamic=False)
    seed=t.tensor(1.,device='npu:0')
    def step(grad):
        x.grad=None
        with t.profiler.record_function('chapter14/forward'):
            y=op(x,i,n)
            t.npu.synchronize()
        with t.profiler.record_function('chapter14/backward'):
            y.backward(grad)
            t.npu.synchronize()
        return y
    entries=[];original=GeConcreteGraph.__call__
    def call(self,*args,**kwargs):
        outputs=original(self,*args,**kwargs)
        entries.append(dict(roles=[type(x).__name__ for x in self._fx_outputs],
            map=self._fx_outputs_mapping,outputs=[meta(x) for x in outputs],
            shares_i=[bool(t._C._is_alias_of(i,x))for x in outputs]))
        return outputs
    with patch.object(GeConcreteGraph,'__call__',call):
        step(None)
    step(seed)
    pr=torch_npu.profiler
    out={'calls':entries}
    for name,val in [('implicit',None),('explicit',seed)]:
        with pr.profile(activities=[pr.ProfilerActivity.CPU,pr.ProfilerActivity.NPU],record_shapes=True,
            on_trace_ready=pr.tensorboard_trace_handler(str(dest/name))):
            y=step(val)
        obs=trace(dest/name)
        obs.update(loss=y.item(),dx=x.grad.cpu().tolist())
        assert obs['loss']==45. and obs['dx']==reference(*inputs)['dx']
        out[name]=obs
        print('SEED',name,len(obs['kernels']),[e['name']for e in obs['kernels']],flush=True)
    dump(dest/'result.json',out)
if __name__=='__main__':run(Path(sys.argv[1]).resolve())
