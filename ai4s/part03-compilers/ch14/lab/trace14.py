"""One profiled, pre-warmed call per trace. No timing inference from profiled latency."""
from subject import *
def main(folder):
    import torch_npu
    assert t.npu.device_count()==1
    t.npu.set_device(0)
    sys.path.insert(0,str(Path(torch_npu.__file__).parent/'dynamo'))
    import torchair
    folder.mkdir()
    out={}
    from extension import installed
    from contextlib import nullcontext
    for k in ['direct','dual','ge','fixed']:
        t._dynamo.reset()
        fn=direct if k=='direct'else dual
        if k in ('ge','fixed'):fn=t.compile(direct if k=='ge' else dual,fullgraph=True,dynamic=False,backend=torchair.get_npu_backend())
        inputs=fixture()
        check(*inputs,4)
        x,i,n=[z.to('npu:0') for z in inputs];x.requires_grad_()
        def step():
            with t.profiler.record_function('chapter14/forward'):
                loss=fn(x,i,n);t.npu.synchronize()
            with t.profiler.record_function('chapter14/backward'):
                loss.backward();t.npu.synchronize()
            return loss
        try:
            with installed(4,3) if k=='fixed' else nullcontext():step()
            x.grad=None
            pr=torch_npu.profiler
            with installed(4,3) if k=='fixed' else nullcontext(), pr.profile(activities=[pr.ProfilerActivity.CPU,pr.ProfilerActivity.NPU],
                    record_shapes=True,profile_memory=True,
                    on_trace_ready=pr.tensorboard_trace_handler(str(folder/k))):
                value=step()
            ref=reference(*inputs)
            assert value.item()==ref['loss'] and x.grad.cpu().tolist()==ref['dx']
            out[k]=dict(y=value.item(),dx=x.grad.cpu().tolist())
        except Exception as e:
            out[k]=error(e)
        print('STEP',k,str(out[k])[:290],flush=True)
    dump(folder/'report.json',out)
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
