"""First update on one representative valid position from each side.
Repeat the same casts and observe local intermediates before cross-position reduction."""
import sys
from pathlib import Path
import torch as t,json,hashlib
def one(n,coefficient,sign,dev):
    p=t.zeros((),device=dev,requires_grad=True)
    x=t.tensor([128.],device=dev);states=[]
    for direction in (1,-1,1,1):
        x=(128+((x.float()-128)+p*sign*direction)*.5).half()
        x.retain_grad();states.append(x)
    loss=.5*((x.float()-128)/(11/16)-coefficient*sign).square().sum()/(2*n)
    loss.backward()
    actual=[int(v.grad.item()*2**24)*sign for v in states[::-1]]
    q=round(-coefficient/(2*n)/(11/16)*2**24)
    for a in actual:assert a==q;q=round(q/2)
    u,v,w,z=actual
    grad=p.grad.item()*2**24
    assert (u+v-w+z)/2==grad
    return dict(terms=actual,grad=grad)
def check(dev):
    return {str(n):[[one(n,c,s,dev)for s in (1,-1)]for c in (.125,-.0625)]for n in [8192,65536]}
if __name__=='__main__':
    if not __debug__:raise RuntimeError('keep assertions enabled')
    t.set_num_threads(1);dev='cpu'
    if '--npu'in sys.argv:
        import torch_npu
        t.npu.set_device(0);dev='npu:0'
    with Path(sys.argv[1]).open('x')as f:
        json.dump(dict(device=dev,torch=t.__version__,source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),rows=check(dev)),f)
