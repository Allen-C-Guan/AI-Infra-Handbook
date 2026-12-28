"""Capture an immutable label table or silently reread a different topology?"""
from subject import *
from torch.utils.checkpoint import checkpoint

class Batch:
    """A synchronous, owned CPU snapshot for one immutable scheduler token."""
    def __init__(self,x,i,n,rows,version):
        a,b=i.detach().clone(),n.detach().clone()
        check(x,a,b,rows)
        self.version,self.width,self.dtype=version,x.size(1),x.dtype
        self.__args=a,b
    def export(self,x,version):
        if self.version!=version:raise ValueError('stale')
        if x.shape!=(len(self.__args[0]),self.width)or x.dtype!=self.dtype or x.device.type!='cpu':raise ValueError('layout')
        return tuple(q.clone()for q in self.__args)
def run(mode):
    x,i,n=fixture();x.requires_grad_()
    p=Batch(x,i,n,4,1)
    _,i2,n2=fixture('last')
    watch=[]
    state=dict(ids=i,version=1)
    old,_=p.export(x,1)
    def compute(x):
        if mode=='guarded':idx=p.export(x,state['version'])[0]
        elif mode=='snapshot':idx=old
        else:idx=state['ids']
        watch.append(idx.tolist())
        return x.new_zeros((4,2)).index_add(0,idx,x)
    y=compute(x) if mode=='plain' else checkpoint(compute,x,use_reentrant=False)
    loss=y.square().sum()
    state.update(ids=i2,version=2)
    r=dict(loss=loss.item(),watch=watch)
    try:loss.backward();r['dx']=x.grad.tolist()
    except ValueError as e:r['error']=str(e)
    return r
def main(path):
    attempts={}
    for key in ('tail','last','empty','short','wrong','swap'):
        data=fixture(key)
        try:p=Batch(*data,4,1)
        except ValueError as e:attempts[key]=str(e)
        else:attempts[key]=[v.tolist() for v in p.export(data[0],1)]
    x,i,n=fixture();p=Batch(x,i,n,4,1)
    i[-1]=3;n[2:]=t.tensor([1,1])
    ci,cn=p.export(x,1);ci.zero_();cn.zero_()
    assert p.export(x,1)[0].tolist()==[0,2,2]
    z={tag:run(tag)for tag in ['plain','latest','snapshot','guarded']}
    dump(path,dict(attempts=attempts,versions=z))
    print(z)
if __name__=='__main__':main(sys.argv[1])
