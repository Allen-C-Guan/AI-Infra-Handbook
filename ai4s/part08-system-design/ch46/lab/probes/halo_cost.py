"""After the initial functional trace, re-run in warm randomised rounds. New result, separate clock."""
from pathlib import Path
import sys,random,math
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import halo
from halo import *
from torch.autograd.graph import saved_tensors_hooks

def measure(rank,folder,seed,params):
    t.set_num_threads(1)
    dist.init_process_group('gloo',rank=rank,world_size=2,init_method=(folder/'pair').as_uri(),
                           timeout=timedelta(seconds=90))
    g=mesh();part=partition(g,rank);ids=part[0]
    x=analytic()[0].view(1,-1).requires_grad_()
    w=t.tensor(params,dtype=t.double,requires_grad=True)
    ref=roll(x,w,g,'dynamic','index',8)
    ref_x,ref_w=t.autograd.grad(ref[-1,0,19],(x,w))
    target=t.zeros_like(x);target[0,19]=1.
    def attempt(name,retain=False):
        inp=x.detach()[:,ids].clone().requires_grad_()
        v=w.detach().clone().requires_grad_()
        halo.counts=[0,0];saved=[]
        def pack(q):
            saved.append([q.untyped_storage().data_ptr(),q.untyped_storage().nbytes(),q.numel()*q.element_size()])
            return q
        dist.barrier()
        start=now()
        if name in ('live','checkpoint'):
            from contextlib import nullcontext
            with saved_tensors_hooks(pack,lambda q:q) if retain else nullcontext():
                states=advance(inp,v,g,part,name,8)
            dx,dw=t.autograd.grad((states[-1]*target[:,ids]).sum(),(inp,v))
            dist.all_reduce(dw)
        else:
            with t.no_grad():
                if name=='restore':
                    prefix=advance(inp,v,g,part,'live',4)
                    p=folder/f'snapshot{rank}.pt'
                    with p.open('wb')as f:
                        t.save(dict(state=prefix[-1].clone(),graph=identity(g),rank=rank,frame=4,
                                    weight=digest(v)),f)
                        f.flush();os.fsync(f.fileno())
                    dist.barrier()
                    record=t.load(p,weights_only=True)
                    assert record['graph']==identity(g) and record['weight']==digest(v)
                    assert record['frame']==4 and record['rank']==rank
                    rest=advance(record['state'],v,g,part,'live',4)
                    states=t.cat([prefix,rest])
                else:states=advance(inp,v,g,part,'live',8)
        dist.barrier();end=now()
        assert (states-ref[:,:,ids]).abs().max().item()<=1e-9
        if name in ('live','checkpoint'):
            assert (dx-ref_x[:,ids]).abs().max().item()<=1e-8 and (dw-ref_w).abs().max().item()<=1e-8
        return dict(us=(end-start)/1000,counts=halo.counts.copy(),
              visible=[len(saved),sum({p:n for p,n,_ in saved}.values()),sum(k for _,_,k in saved)])
    keys=['forward','restore','live','checkpoint']
    first={k:attempt(k)for k in keys}
    rng=random.Random(seed);values=[]
    for j in range(-2,9):
        rng.shuffle(keys)
        data={k:attempt(k)for k in keys}
        if j>=0:values.append(data)
    records={k:attempt(k,True)for k in ('live','checkpoint')}
    (folder/f'{rank}.json').write_text(json.dumps(dict(seed=seed,order=rank,graph=identity(g),weight=digest(w),
                   first=first,warm=2,rows=values,hook=records),separators=(',',':')))
    dist.destroy_process_group()
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    src=json.loads(Path(sys.argv[1]).read_text())
    f=Path(sys.argv[2]).resolve();f.mkdir()
    mp.spawn(measure,args=(f,src['seed'],src['weights']['dynamic']),nprocs=2,join=True)
    (f/'both.json').write_text(json.dumps([json.loads((f/f'{i}.json').read_text())for i in (0,1)],separators=(',',':')))
    print('warm halo checked')
