"""Migrate row state without changing global identities. A topology version is not an owner table."""
from exchange import *

def order_for(old,new,i):
    # old and new are globally known in this small prototype. Each rank enumerates its own sends.
    own=np.flatnonzero(old==i)
    target=np.flatnonzero(new==i)
    rows=[np.flatnonzero(new[own]==j) for j in (0,1)]
    inbound=[np.flatnonzero((new==i)&(old==j))for j in (0,1)]
    pack=np.concatenate(rows)
    recv=np.concatenate(inbound)
    inv=np.argsort(recv)
    assert np.array_equal(recv[inv],target)
    return dict(pack=pack,unpack=inv,source=tuple(map(len,rows)),dest=tuple(map(len,inbound)),
                old=own,new=target,arrival=recv)
class Transfer:
    def __init__(self,old,new,i,dev):
        a=order_for(old,new,i)
        self.send=tensor(a['pack'],dev)
        self.recv=tensor(a['unpack'],dev)
        self.source=a['source']
        self.dest=a['dest']
    def __call__(self,x):
        y=Packet.apply(x.index_select(0,self.send),self.source,self.dest)
        return y.index_select(0,self.recv)

def position(coords):
    p=np.asarray(coords,dtype=np.int64)
    owner=ints(p>=6)
    dist=np.abs(p[:,None]-p[None,:])
    dst,src=np.where((dist>0)&(dist<=4))
    w=np.ones(len(src),np.float32)
    return Graph(len(p),src,dst,w),owner

def run(i,n,dev,p,seed,sync):
    assert n==2
    before=[0,2,4,7,9,11];after=[0,2,4,5,9,11]
    g0,old=position(before)
    g1,new=position(after)
    old_id,new_id=[np.flatnonzero(ids==i)for ids in (old,new)]
    x=t.tensor([[1.,2.,4.,8.,16.,32.]]).T.contiguous()
    feedback=t.tensor([2.,3.,5.,7.,11.,13.])[:,None]
    history=t.arange(6).view(-1,1).float()+100
    state=t.cat((x,history),1)
    incoming=state[old_id].to(dev).requires_grad_()
    plan0=build(g0,old);plan1=build(g1,new);keep=build(g1,old)
    operators=[Operator(g0,plan0,i,dev,0),Operator(g1,plan1,i,dev,1),Operator(g1,keep,i,dev,1)]
    obsolete=operators[0](incoming[:,:1]).detach().cpu()
    try:operators[0](incoming[:,:1],1)
    except ValueError as e:error=str(e)
    else:raise AssertionError('bad generation')
    # Construct new owners, send state, then use a matching new dependency table.
    mover=Transfer(old,new,i,dev)
    out=mover(incoming)
    equal(out,state[new_id])
    y=operators[1](out[:,:1],1)
    ref=cpu_reference(g1,x,feedback)
    equal(y,ref[0][new_id])
    grad,=t.autograd.grad(y,incoming,feedback[new_id].to(dev))
    equal(grad,t.cat((ref[1][old_id],t.zeros(len(old_id),1)),1))
    # Moving is a choice. Updating dependencies is mandatory.
    stay=operators[2](incoming[:,:1],1)
    equal(stay,ref[0][old_id])
    back=Transfer(new,old,i,dev)(y.detach())
    equal(back,stay.detach().cpu())
    delta=float((obsolete-stay.detach().cpu()).abs().max())
    return dict(before=before,after=after,ids=[old_id.tolist(),new_id.tolist()],old_edges=len(g0.src),
        new_edges=len(g1.src),moves={k:(v.tolist() if hasattr(v,'tolist')else v)for k,v in order_for(old,new,i).items()},
        borrowed=[z[i].receive.tolist()for z in [plan0,plan1,keep]],
        previous=obsolete.ravel().tolist(),stale_error=delta,reject=error,history=out.detach().cpu().tolist(),
        result=y.detach().cpu().ravel().tolist(),resident=stay.detach().cpu().ravel().tolist(),
        dx=grad.cpu().tolist(),reference=[v.flatten().tolist() for v in ref[:2]])
if __name__=='__main__':trial(run)
