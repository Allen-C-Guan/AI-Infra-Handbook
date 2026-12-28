"""Join shadows DDP operations. A different optimizer state is an observable result."""
from gradient import *
def check_join(i,dev,initial):
    model,_=setup(dev)
    optim=t.optim.SGD(model.parameters(),lr=.25,momentum=.5)
    p=model.module.bias
    data=[1.]if i==0 else [1.,2.]
    values=[]
    with model.join(divide_by_initial_world_size=initial):
        for coefficient in data:
            optim.zero_grad(set_to_none=True)
            loss=-model(t.tensor([coefficient],device=dev)).sum()
            loss.backward()
            optim.step()
            values.append([p.grad.item(),p.item(),optim.state[p]['momentum_buffer'].item()])
    after=[p.item(),optim.state[p]['momentum_buffer'].item()]
    assert near(after[0],.625 if initial else .875)
    # Compare state on both ranks after every participant has left join.
    optim.zero_grad(set_to_none=True)
    (model(t.ones(1,device=dev)).sum()*0.).backward()
    optim.step()
    return dict(initial=initial,rank=i,history=values,after=after,next=p.item())
def custom(i,dev):
    model,_=setup(dev)
    seen=[]
    try:
        with model.join(throw_on_early_termination=True):
            for j in range(i+1):
                model.zero_grad(set_to_none=True)
                y=model(t.ones(1,device=dev))
                count=t.ones(1,device=dev)
                dist.all_reduce(count) # extra operation AFTER the participating DDP forward
                y.sum().backward()
                seen.append(count.item())
    except RuntimeError as e:
        assert len(seen)==1 and ('exhaust' in str(e)or 'early' in str(e))
        return dict(message=str(e),counts=seen)
    raise AssertionError('expected the explicit early-exit guard')
def run(i,n,dev,path,seed,sync):
    assert dev=='cpu'
    a=check_join(i,dev,True);b=check_join(i,dev,False);c=custom(i,dev)
    return dict(initial=a,effective=b,guard=c)
if __name__=='__main__':trial(run)
