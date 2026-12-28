"""An additional diagnostic pass. Boundaries force completion and affect scheduling."""
from pathlib import Path
import os,sys
here=Path(__file__).resolve()
sys.path.insert(0,str(here.parents[1]))
import activations as a,run
import torch_npu
t=a.t
if not __debug__:raise RuntimeError('enable checks')
if not os.environ['ASCEND_RT_VISIBLE_DEVICES'].isdigit():raise ValueError('select one idle 950DT')
t.set_num_threads(1)
t.npu.set_device(0)
assert '950DT'in t.npu.get_device_name(0)
t.npu.matmul.allow_hf32=False
def probe(data,mode,ref):
    sync=t.npu.synchronize
    x,w=(v.detach().requires_grad_() for v in data)
    n=len(x)
    sync()
    start=t.npu.memory_allocated()
    history=[]
    def note(k):
        sync()
        history.append([k,t.npu.memory_allocated()-start,t.npu.max_memory_allocated()-start])
        t.npu.reset_peak_memory_stats()
    t.npu.reset_peak_memory_stats()
    def tile(q,k):
        h=q@k.T
        return h.relu().square().sum()
    def module(q,k):
        if mode in ('recompute','tiles'):
            return a.checkpoint(tile,q,k,use_reentrant=False,preserve_rng_state=False)
        return tile(q,k)
    u=x@w
    size=256 if mode in ('split','tiles')else n
    loss=sum(module(q,u)for q in u.split(size,dim=0))/(n*n)
    # Do not keep local names alive past the end of forward any longer than in task().
    note('forward')
    grad=t.autograd.grad(loss,(x,w))
    note('backward')
    y=[a.stamp(z)for z in (loss,*grad)]
    assert y==ref
    return dict(history=history,values=y)
def check(n,seed):
    data=a.pair_inputs(n,'npu:0',seed+n)
    q={}
    for k in ['full','split','recompute','tiles']:
        ref=[a.stamp(v)for v in a.task(data,k)]
        q[k]=probe(data,k,ref)
    return q
seed=int(sys.argv[2])
a.save(sys.argv[1],dict(seed=seed,source=run.hashed(here),programs=run.hashes(),torch=t.version.git_version,
   ext=torch_npu.version.git_version,physical=int(os.environ['ASCEND_RT_VISIBLE_DEVICES']),
   cases={str(n):check(n,seed)for n in (512,2048)}))
