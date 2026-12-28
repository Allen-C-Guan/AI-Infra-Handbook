"""One group for the corresponding timed shapes and diagnostic passes."""
from world import *
import shard,groups,intervals,ledger,activations,loadstate
def paired(i,n,dev,path,seed,sync):
    out={}
    for label,fn in [('shard',shard.run),('groups',groups.run),('intervals',intervals.run)]:
        if label=='intervals' and dev=='cpu':continue
        p=path/label;p.mkdir()
        sync();dist.barrier();sync()
        out[label]=fn(i,n,dev,p,seed,sync)
    return out
def local(path,seed,device):
    t.set_num_threads(1)
    dev='cpu'
    meta=dict(torch=t.__version__,git=t.version.git_version,cpus=sorted(os.sched_getaffinity(0)))
    if device:
        import torch_npu
        t.npu.set_device(0)
        dev='npu:0'
        t.npu.matmul.allow_hf32=False
        meta.update(ext=torch_npu.__version__,revision=torch_npu.version.git_version,
             name=t.npu.get_device_name(0),physical=int(os.environ['ASCEND_RT_VISIBLE_DEVICES'].split(',')[0]))
    a=ledger.run(dev)
    b=loadstate.run(dev,seed)
    c=activations.run(dev,seed)
    save(path,dict(seed=seed,meta=meta,ledger=a,loadstate=b,activations=c))
if __name__=='__main__':
    if sys.argv[1]=='local':local(sys.argv[2],int(sys.argv[3]),'--npu'in sys.argv)
    else:trial(paired)
