"""Two samples by two spatial owners. Compare real DDP and explicit sum groups."""
from world import *
from torch.distributed.device_mesh import DeviceMesh
from torch.nn.parallel import DistributedDataParallel as DDP
class Borrow(t.autograd.Function):
    @staticmethod
    def forward(ctx,edge,side,group):
        ctx.side=side;ctx.group=group
        slots=edge.new_empty((2,edge.numel()))
        dist.all_gather_into_tensor(slots,edge.view(1,-1).contiguous(),group=group)
        return slots[1-side].clone()
    @staticmethod
    def backward(ctx,adj):
        slots=adj.new_empty((2,adj.numel()))
        dist.all_gather_into_tensor(slots,adj.reshape(1,-1).contiguous(),group=ctx.group)
        return slots[1-ctx.side],None,None

def local_update(q,side,group,detach):
    edge=q[-1 if side==0 else 0]
    other=Borrow.apply(edge,side,group)
    if detach:other=other.detach()
    left=other if side else q[0]
    right=q[-1]if side else other
    table=t.cat([left[None],q,right[None]])
    return (table[:-2]+2*table[1:-1]+table[2:])*.25

def data():
    x=t.tensor([[[1.,2],[4,1],[2,3],[8,2],[3,1]],[[2.,1],[3,2],[5,4],[1,1],[3,5]]])
    w=t.tensor([[1.,-1.],[2.,1.]])
    mask=t.tensor([[1.,1.,1.,1.,0.],[1.,0.,0.,1.,1.]])
    return x,w,mask
def oracle():
    x,w,valid=data();x.requires_grad_();w.requires_grad_()
    y=t.stack([stencil(v@w)for v in x])
    err=.5*y.square().sum(-1)*valid
    count=valid.sum()
    loss=err.sum()/count
    sample_loss=(err.sum(1)/valid.sum(1)).mean()
    dx,dw=t.autograd.grad(loss,(x,w))
    return dict(y=y.detach(),dx=dx,dw=dw,loss=loss.item(),sample=sample_loss.item(),each=err.detach())

class Model(t.nn.Module):
    def __init__(self,w):
        super().__init__()
        self.w=t.nn.Parameter(w.clone())
    def forward(self,x):return x@self.w

def run(i,n,dev,p,seed,sync):
    assert n==4
    kind='cpu' if dev=='cpu'else'npu'
    mesh=DeviceMesh(kind,t.arange(4).view(2,2),mesh_dim_names=('sample','space'))
    row,col=mesh.get_group('space'),mesh.get_group('sample')
    item,side=mesh.get_coordinate()
    partners=[dist.get_process_group_ranks(g) for g in (row,col)]
    assert partners==[[2*item,2*item+1],[side,side+2]]
    original,w,m=data()
    sl=slice(0,3) if side==0 else slice(3,5)
    local=original[item,sl].clone().to(dev)
    weight=w.to(dev)
    mask=m[item,sl].to(dev)
    expected=oracle()
    def combine(x):
        v=x.detach().clone()
        dist.all_reduce(v,group=row)
        a=v.clone()
        dist.all_reduce(v,group=col)
        return a,v
    def small(v):return v.detach().cpu().tolist()
    count_row,count=combine(mask.sum().reshape(1))
    records={}
    for mode in ('sum','cut','ddp','local'):
        use_ddp=mode in ('ddp','local')
        a=local.detach().clone().requires_grad_()
        layer=Model(weight)
        model=DDP(layer,device_ids=[i] if dev!='cpu'else None,broadcast_buffers=False) if use_ddp else layer
        mid=model(a)
        y=local_update(mid,side,row,mode=='cut')
        equal(y,expected['y'][item,sl])
        err=(.5*y.square().sum(-1)*mask).sum()
        num_row,num=combine(err.reshape(1))
        if mode=='local':
            objective=err/mask.sum()   # Wrong here. The experiment guarantees every owner has a valid point.
        else:objective=err*(n if use_ddp else 1)/count[0]
        objective.backward()
        dx=a.grad/(n if use_ddp else 1)
        shard=layer.w.grad
        if use_ddp:
            sample=None;global_grad=shard
        else:sample,global_grad=combine(shard)
        sync()
        if mode in ('sum','ddp'):
            t.testing.assert_close(dx.cpu(),expected['dx'][item,sl])
            t.testing.assert_close(global_grad.cpu(),expected['dw'])
        else:assert not t.allclose(global_grad.cpu(),expected['dw'])
        records[mode]=dict(y=small(y),objective=objective.item(),dx=small(dx),w=small(global_grad),
               local_grad=None if use_ddp else small(shard),row_grad=None if use_ddp else small(sample),
               num=[num_row.item(),num.item()],global_max_error=float((global_grad.cpu()-expected['dw']).abs().max()))
        del model,layer
    return dict(coord=[item,side],groups=partners,local=small(local),counts=[mask.sum().item(),count_row.item(),count.item()],
              records=records)
if __name__=='__main__':trial(run)
