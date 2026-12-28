"""Two domain readers per sample, and independent owners of each parameter shard."""
from shard import *
def sample(r):
    return (t.arange(12,dtype=t.float32).reshape(4,3)+r+1)/8
def run(i,n,dev,path,seed,sync):
    assert n==4
    whole=init_device_mesh(dev.split(':')[0],(2,2),mesh_dim_names=('dp','space'))
    param_group=whole['dp'].get_group()
    domain=whole['space'].get_group()
    dp,area=divmod(i,2)
    assert dist.get_rank(param_group)==dp and dist.get_rank(domain)==area
    control=matrices([3,4])
    y=[control(sample(k))for k in range(2)]
    loss=sum(.5*z.square().sum() for z in y)/2
    loss.backward()
    expected=control[0].weight.grad
    initial=control[0].weight.detach()
    cases={}
    for mode in ('partition','omit','replica','double'):
        model=matrices([3,4],dev)
        fully_shard(model,mesh=whole['dp'],reshard_after_forward=True)
        opt=t.optim.SGD(model.parameters(),lr=1/256,foreach=False)
        p=model[0].weight
        local=sample(dp)
        if mode in ('partition','omit'):local=local.chunk(2,0)[area]
        x=local.to(dev)
        z=model(x)
        owned=z if mode!='replica'else z.chunk(2,0)[area]
        obj=.5*owned.square().sum()
        obj.backward()
        part=p.grad.to_local()
        raw=part.detach().cpu().clone()
        if mode!='omit':
            with t.no_grad():dist.all_reduce(part,group=domain)
        saved=p.grad.to_local().detach().cpu().clone()
        ref=expected.chunk(2,0)[dp]
        mismatch=float((saved-ref).abs().max())
        if mode in ('partition','replica'):assert mismatch<1e-6
        elif mode=='double':t.testing.assert_close(saved,ref*2);assert mismatch>0
        else:assert mismatch>0
        opt.step()
        got=p.to_local().detach().cpu()
        ideal=initial.chunk(2,0)[dp]-ref/256
        cases[mode]=dict(x=stamp(x),activation=stamp(z),read=stamp(owned),ref=ref.tolist(),
           before=raw.tolist(),gradient=saved.tolist(),error=mismatch,
           update=got.tolist(),update_error=float((got-ideal).abs().max()))
    return dict(mesh=whole.mesh.tolist(),dp=dist.get_process_group_ranks(param_group),
              area=dist.get_process_group_ranks(domain),cases=cases)
if __name__=='__main__':trial(run)
