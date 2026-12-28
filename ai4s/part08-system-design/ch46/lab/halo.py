"""Two real Gloo ranks. Duplicate the interface flux, never gather the global input inside advance()."""
from plate import *
from torch.utils.checkpoint import checkpoint
import torch.distributed as dist
import torch.multiprocessing as mp
from datetime import timedelta
import time,os,sys,io
now=time.perf_counter_ns

def exchange(v,tag):
    a=v.contiguous();target=t.empty_like(a)
    peer=1-dist.get_rank()
    tasks=[dist.P2POp(dist.isend,a,peer,tag=tag),dist.P2POp(dist.irecv,target,peer,tag=tag)]
    if peer==0:tasks.reverse()
    ops=dist.batch_isend_irecv(tasks)
    for op in ops:op.wait()
    return target

class Face(t.autograd.Function):
    @staticmethod
    def forward(ctx,x):
        counts[0]+=1
        return exchange(x,10)
    @staticmethod
    def backward(ctx,grad):
        counts[1]+=1
        return exchange(grad,11)

def partition(g,rank):
    # List an interface twice, once for each owner. Orient every local edge outwards.
    side=t.arange(48).reshape(6,8)[:,rank*4:(rank+1)*4].flatten().tolist()
    inverse={v:i for i,v in enumerate(side)}
    rows=[];seams=[]
    for e,(a,b)in enumerate(zip(g.a.tolist(),g.b.tolist())):
        if a in inverse and b in inverse:rows.append([inverse[a],inverse[b],e])
        elif (a in inverse)!=(b in inverse):
            owner=a if a in inverse else b
            seams.append([inverse[owner],e])
    assert len(rows)==38 and len(seams)==6
    left,right,ix=t.tensor(rows).T
    border,iy=t.tensor(seams).T
    return (t.tensor(side),left,right,ix,border,iy)
def local(z,w,g,p,mode):
    ids,a,b,ix,face,iy=p
    def q(a,b,i):
        diff=b-a
        return diff*g.geom[i]*factor(w[0]+w[1]*g.ratio[i]+w[2]*4*diff.square())
    u=q(z[:,a],z[:,b],ix)
    net=t.zeros_like(z).index_add(1,a,u).index_add(1,b,-u)
    if mode!='cut':
        own=z[:,face]
        other=Face.apply(own)
        if mode=='detach':other=other.detach()
        v=q(own,other,iy)
        net=net.index_add(1,face,v)
    return z+g.inv[ids]*net

def advance(local_x,w,g,p,mode,steps):
    frames=[]
    x=local_x
    for _ in range(steps):
        x=(checkpoint(lambda z,u:local(z,u,g,p,mode),x,w,use_reentrant=False)
           if mode=='checkpoint'else local(x,w,g,p,mode))
        frames.append(x)
    return t.stack(frames)
def run(rank,folder,seed,params):
    global counts
    t.set_num_threads(1)
    dist.init_process_group('gloo',rank=rank,world_size=2,init_method=(folder/'rendezvous').as_uri(),
                           timeout=timedelta(seconds=80))
    g=mesh();p=partition(g,rank);ids=p[0]
    x=analytic()[0].view(1,-1)
    probe=t.zeros_like(x);probe[0,19]=1. # Left owner, immediately beside the cut.
    w=t.tensor(params,dtype=t.double)
    z=x.clone().requires_grad_(True);weight=w.clone().requires_grad_(True)
    y=roll(z,weight,g,'dynamic','index',8)
    dx,dw=t.autograd.grad((y[-1]*probe).sum(),(z,weight))
    summary={}
    for mode in ('live','cut','detach','checkpoint','resume'):
        counts=[0,0]
        inp=x[:,ids].clone().requires_grad_(True);coeff=w.clone().requires_grad_(True)
        dist.barrier()
        start=now();storage=0
        if mode=='resume':
            with t.no_grad():
                path=advance(inp,coeff,g,p,'live',4)
                before=now()
                state=dict(version=4,x=path[-1].clone(),params=digest(w),graph=identity(g),rank=rank)
                file=folder/f'state{rank}.pt'
                with file.open('xb')as f:
                    t.save(state,f);f.flush();os.fsync(f.fileno())
                dist.barrier()
                load=t.load(file,weights_only=True)
                assert (load['version'],load['rank'],load['params'],load['graph'])==(4,rank,digest(w),identity(g))
                storage=file.stat().st_size
                extra=advance(load['x'],coeff,g,p,'live',4)
                forward=t.cat((path,extra))
            grads=None
        else:
            forward=advance(inp,coeff,g,p,mode,8)
            dinput,dc=t.autograd.grad((forward[-1]*probe[:,ids]).sum(),(inp,coeff))
            dist.all_reduce(dc)
            grads=dict(input=dinput.tolist(),param=dc.tolist(),x_error=(dx[:,ids]-dinput).abs().max().item(),
                       w_error=(dw-dc).abs().max().item())
        dist.barrier()
        end=now()
        area=DT/g.inv[ids]
        balance=((forward.detach()-inp.detach())*area).sum((1,2))
        dist.all_reduce(balance)
        errors=(forward.detach()-y.detach()[:,:,ids]).abs().amax((1,2))
        report=dict(counts=counts,us=(end-start)/1000,filesize=storage,balance=balance.tolist(),
                    error=errors.tolist(),last=forward[-1].detach().tolist(),grad=grads)
        summary[mode]=report
    package=dict(rank=rank,seed=seed,graph=identity(g),weight=digest(w),placement=[a.tolist()for a in p],
             maps=digest([a.tolist()for a in p]),runs=summary,target=19,reference=dx.tolist(),baseline=y[-1].detach().tolist())
    (folder/f'rank{rank}.json').write_text(json.dumps(package,separators=(',',':')))
    dist.destroy_process_group()
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    src=json.loads(Path(sys.argv[1]).read_text())
    folder=Path(sys.argv[2]).resolve();folder.mkdir()
    mp.spawn(run,args=(folder,src['seed'],src['weights']['dynamic']),nprocs=2,join=True)
    rows=[json.loads((folder/f'rank{k}.json').read_text())for k in [0,1]]
    assert rows[0]['maps']!=rows[1]['maps']
    for a in rows:
        assert max(a['runs']['live']['error'])<1e-9 and a['runs']['live']['grad']['x_error']<1e-8
        assert max(a['runs']['cut']['error'])>1e-5
    assert rows[1]['runs']['detach']['grad']['x_error']>1e-4
    (folder/'halo.json').write_text(json.dumps(rows,separators=(',',':')))
    print('halo checked')
