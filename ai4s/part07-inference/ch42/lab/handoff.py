"""A local DLPack round trip and a deliberate early reuse while storage is still held."""
from service import t,aslist
import numpy as np
from contextlib import nullcontext

def exchange(dev):
    accelerator=dev!='cpu'
    sync=t.npu.synchronize if accelerator else lambda:None
    base=t.arange(12,dtype=t.float32).reshape(3,4).to(dev)
    raw=base.T
    sync()
    def tag(x):
        try:return list(map(int,x.__dlpack_device__()))
        except ValueError as e:return str(e).splitlines()[0]
    calls=[]
    class Source:
        def __dlpack_device__(self):
            calls.append('device')
            return raw.__dlpack_device__()
        def __dlpack__(self,**kw):
            calls.append(sorted(kw))
            return raw.__dlpack__(**kw)
    through=t.from_dlpack(raw)
    other=t.from_dlpack(t.utils.dlpack.to_dlpack(raw))
    seen=t.from_dlpack(Source())
    del other
    assert raw.data_ptr()==through.data_ptr()==seen.data_ptr()
    desc=dict(tag=tag(raw),layout=list(through.stride()),ptr=through.data_ptr()==raw.data_ptr(),
             value=aslist(through),calls=calls,name=t.from_dlpack.__name__,before=aslist(raw[0]))
    # Simulate an application returning a slot to a pool while the consumer still holds a view.
    # Fully ordered, no free while in use.
    kept=through.clone();sync()
    base.fill_(90);sync()
    desc.update(late=aslist(through[0]),private=aslist(kept[0]))
    assert t.equal(through,base.T)and desc['private']==[0,4,8]
    del base,raw
    assert aslist(through[0])==[90,90,90]
    desc['after_drop']=aslist(through[0])
    source=t.tensor([2.,3.],device=dev,requires_grad=True)
    try:source.__dlpack__()
    except (BufferError,RuntimeError)as e:desc['export']=str(e).splitlines()[0]
    else:raise AssertionError('unexpected tracked export')
    sync();alias=t.from_dlpack(source.detach());sync()
    local=alias.detach().requires_grad_()
    back=t.autograd.grad(local.square().sum(),(local,source),allow_unused=True)
    desc['derivatives']=list(map(aslist,back))
    if not accelerator:
        view=np.from_dlpack(source.detach())
        assert np.shares_memory(view,source.detach().numpy())
        desc['numpy']=[view.flags.writeable,view.tolist()]
    else:
        # For this implementation explicitly connect streams and protect both owners.
        a,b=t.npu.Stream(),t.npu.Stream()
        x=t.zeros(12,device=dev);sync()
        ready=t.npu.Event();consumed=t.npu.Event()
        with t.npu.stream(a):
            x.fill_(7)
            ready.record(a)
        with t.npu.stream(b):
            b.wait_event(ready)
            dst=t.from_dlpack(x)
            copy=dst.clone()
            consumed.record(b)
        with t.npu.stream(a):
            a.wait_event(consumed)
            x.fill_(19)
        sync()
        desc['ordered']=[a!=b,ready.query(),consumed.query(),copy[0].item(),dst[0].item()]
        assert dst.data_ptr()==x.data_ptr() and desc['ordered']==[True,True,True,7,19]
    return desc
