"""Private teaching harness for L38/39. Call only with finite, controlled inputs."""
from pathlib import Path
import ctypes as c
ROOT=Path(__file__).resolve().parents[2]
LIB=ROOT/'.cache/follow/action/libaction.so'
def reference(t):
    return (t*0.375+0.125).clamp(-0.25,0.5)
def supported(x):
    import torch
    return (x.device.type=='npu' and x.device.index==torch.npu.current_device()
            and x.dtype==torch.float32 and x.is_contiguous() and not x.requires_grad
            and x.numel()<=2**29 and x.data_ptr()%32==0)
class Engine:
    def __init__(self):
        self.lib=c.CDLL(str(LIB))
        self.start=self.lib.action_forward
        self.start.argtypes=[c.c_void_p]*3+[c.c_uint32]*4
        self.start.restype=c.c_int
    def bind(self,x,y,tile=1024,blocks=16,buffers=1):
        import torch
        if not (supported(x) and supported(y) and x.shape==y.shape
                and x.untyped_storage().data_ptr()!=y.untyped_storage().data_ptr()):
            raise ValueError('two independent contiguous FP32 allocations required')
        if not (8<=tile<=8192 and tile%8==0 and 1<=blocks<=64 and buffers in (1,2)):
            raise ValueError('unsupported tiling')
        n=x.numel()
        if not n:raise ValueError('handle empty tensors before binding')
        grid=min(blocks,(n+tile-1)//tile)
        args=(torch.npu.current_stream().npu_stream,x.data_ptr(),y.data_ptr(),n,tile,grid,buffers)
        def run(owners=(x,y)):
            if self.start(*args)!=0:raise RuntimeError('invalid launch')
        return run
    def evaluate(self,x,tile=1024,blocks=16,buffers=1):
        import torch
        if x.numel()==0 or not supported(x):
            return reference(x),False
        y=torch.empty_like(x)
        call=self.bind(x,y,tile,blocks,buffers)
        torch.npu.synchronize()
        call()
        torch.npu.synchronize()
        return y,True
