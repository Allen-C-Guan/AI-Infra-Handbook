"""Test installed PhysicsNeMo halo operations without patching device checks."""
from world import *
from torch.utils._python_dispatch import TorchDispatchMode
from torch.distributed.device_mesh import init_device_mesh
from strip import initial

class Calls(TorchDispatchMode):
    def __init__(self):self.ops=[]
    def __torch_dispatch__(self,op,types,args=(),kwargs=None):
        value=op(*args,**(kwargs or {}))
        name=str(op)
        if 'c10d' in name or name.startswith(('aten.index_select.','aten.clone.','aten.add_.','aten.cat.')):
            def describe(x):
                if isinstance(x,t.Tensor):return list(x.shape)
                if isinstance(x,(tuple,list)):return [describe(i)for i in x]
                if isinstance(x,(int,str)):return x
            self.ops.append([name,describe(args),describe(value)])
        return value

def run(r,n,dev,p,seed,sync):
    import physicsnemo.domain_parallel.shard_utils.halo as hn
    from importlib.metadata import version
    assert dev=='cpu'
    mesh=init_device_mesh('cpu',(2,))
    trials={}
    for k in (1,2):
        for mode in ('a2a','p2p'):
            for asynchronous in (False,True):
                key=f'{k}/{mode}/{int(asynchronous)}'
                x=t.tensor(initial(),dtype=t.float32).chunk(2)[r].clone().requires_grad_()
                stage='configure'
                try:
                    config=hn.HaloConfig(0,0,k,communication_method=mode,async_op=asynchronous)
                    stage='pad'
                    with Calls()as obs:y=hn.halo_padding(x,mesh,config)
                    assert mode=='a2a'
                    seedvec=t.arange(len(y))+1.+10*r
                    master=seedvec.clone()
                    with Calls()as back:
                        ones=t.autograd.grad(y.sum(),x,retain_graph=True)[0]
                        g=t.autograd.grad(y,x,seedvec)[0]
                    assert t.equal(master,seedvec)
                    xr=t.tensor(initial(),dtype=t.float32).requires_grad_()
                    both=xr[:5+k],xr[5-k:]
                    for local,v in [(ones,False),(g,True)]:
                        weights=[t.arange(len(w))+1.+10*i if v else t.ones_like(w) for i,w in enumerate(both)]
                        dx=t.autograd.grad(both,xr,weights,retain_graph=True)[0]
                        assert t.equal(local,dx.chunk(2)[r]) and t.equal(y,both[r])
                    trials[key]=dict(y=y.tolist(),grad=g.tolist(),ones=ones.tolist(),forward=obs.ops,backward=back.ops)
                except ValueError as exc:
                    assert mode=='p2p' and stage==('configure' if asynchronous else 'pad')
                    trials[key]=dict(error=str(exc),stage=stage)
    return dict(version=version('nvidia-physicsnemo'),file_hash=sha(Path(hn.__file__).read_bytes()),cases=trials)

if __name__=='__main__':trial(run)
