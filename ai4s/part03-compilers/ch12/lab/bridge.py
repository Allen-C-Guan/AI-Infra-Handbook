"""Repeat the exact graph handed over by volume 2; perturb only its mapping."""
from pathlib import Path
from torch.fx.experimental.proxy_tensor import make_fx
from fields import store,digest
import torch as t
import sys,os
from lower import invoke
def score(q,w,idx):
    def energy(x,a):
        y=x.new_zeros((4,1)).index_add(0,idx,a*x)
        return y.square().sum()/2
    for i in range(2):
        q=q-(1/3)*t.func.grad(energy,argnums=0)(q,w[i])
    return q[1,0]
def main(folder):
    t.set_num_threads(1)
    folder=folder.resolve();folder.mkdir()
    os.environ['TORCHINDUCTOR_CACHE_DIR']=str(folder/'cache')
    x=t.tensor([[2.],[3.],[-1.]])
    w=t.ones(2)
    ids=t.tensor([0,2,2])
    grad=t.func.grad_and_value(score,argnums=(0,1))
    program=make_fx(grad)(x,w,ids)
    assert digest(program.code)=='ebc6c1ae16b10efe284eef9fd584deaabd1f97a93d3553ad48a05b84a378946f'
    alt=t.tensor([0,2,3])
    v=invoke('repeat',folder,program,(x,w,ids),variants=[(x,w,alt)])
    assert len(v['graphs'])==1
    for result,truth in zip(v['outputs'],((19/9,-4/9,[0,5/9,-4/9]),(4/3,-4/3,[0,4/9,0]))):
        (dx,dw),value=result['values']
        for u,r in [(value,truth[0]),(dw,[truth[1]]*2),(dx,[[i]for i in truth[2]])]:
            t.testing.assert_close(t.tensor(u),t.tensor(r,dtype=t.float32),rtol=0,atol=1e-6)
    v['input_graph']=program.code
    store(folder/'record.json',v)
if __name__=='__main__':main(Path(sys.argv[1]))
