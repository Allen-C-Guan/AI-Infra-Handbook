"""Separate user-side reference conversion from the GradScaler's reciprocal."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from world import *
from torch.utils._python_dispatch import TorchDispatchMode
class Count(TorchDispatchMode):
    def __init__(self):self.steps=[]
    def __torch_dispatch__(self,fn,types,args=(),kwargs=None):
        result=fn(*args,**(kwargs or {}))
        if t.is_tensor(result):self.steps.append([str(fn),str((kwargs or {}).get('dtype')),str(result.dtype)])
        return result
def run(dev):
    p=t.nn.Parameter(t.zeros((),device=dev))
    opt=t.optim.SGD([p],lr=1.,foreach=False)
    scaler=t.amp.GradScaler(dev.split(':')[0],init_scale=1024.)
    scaler.scale(p.half().float()*2**-26).backward()
    print('before unscale',flush=True)
    monitor=Count()
    with monitor:scaler.unscale_(opt)
    sync(dev);print('after unscale',flush=True)
    g=p.grad.item()
    scaler.step(opt);scaler.update()
    a=t.tensor([.06882389634847641,.05797220394015312],device=dev)
    left=a.double().cpu();right=a.cpu().double()
    return dict(scaler=scaler.__class__.__module__,calls=monitor.steps,unscaled=g,updated=p.item(),
        early=[kind(left.dtype),left.norm().item()],late=[kind(right.dtype),right.norm().item()])
if __name__=='__main__':save(sys.argv[1],dict(source=sha(Path(__file__).read_bytes()),data=run(select('--npu'in sys.argv))))
