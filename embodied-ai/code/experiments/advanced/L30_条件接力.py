"""Two NPU, local HCCL, BF16 synthetic arrays at sizes from L22. No model, no multi-node claims."""
from pathlib import Path
from time import perf_counter_ns
from statistics import median
import sys,json,datetime,os,random
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/advanced/L30.json'
SHAPES={'action':[1,50,32],'latent':[1,44160,192],'policy':[36,2,2048,8,128],'video':[64,2,4096,8,128]}

def worker(rank,ids,store):
    import torch,torch_npu,torch.distributed as dist,math
    device='npu:'+str(ids[rank])
    torch.npu.set_device(device)
    dist.init_process_group('hccl',init_method='file://'+str(store),rank=rank,world_size=2,timeout=datetime.timedelta(seconds=240))
    try:
        torch.manual_seed(614+rank)
        sync=torch.npu.synchronize
        x=torch.randn(4096,4096,dtype=torch.bfloat16,device=device)
        y=torch.randn_like(x)
        z=torch.empty_like(x)
        def compute():
            for _ in range(24):torch.mm(x,y,out=z)
        compute()
        sync()
        ref=z.clone()
        rng=random.Random(912)
        records=[]
        for name,shape in SHAPES.items():
            t=torch.empty(*shape,dtype=torch.bfloat16,device=device)
            seq=['send']
            if name=='policy':seq+=['parts','math','serial','overlap']
            for rep in range(-3,13):
                rng.shuffle(seq)
                for tag in seq:
                    t.fill_(rep+20 if rank==0 else -5.)
                    z.zero_()
                    parts=list(t.unbind()) if tag=='parts' else [t]
                    sync()
                    dist.barrier()
                    sync()
                    stamp=perf_counter_ns()
                    if tag=='overlap':
                        job=dist.broadcast(t,src=0,async_op=True)
                        compute()
                        job.wait()
                    else:
                        if tag!='math':
                            for p in parts:dist.broadcast(p,src=0)
                        if tag=='serial':sync()
                        if tag in ('math','serial'):compute()
                    sync()
                    duration=(perf_counter_ns()-stamp)/1e6
                    times=torch.tensor([duration if rank==0 else 0.,duration if rank==1 else 0.],device=device)
                    dist.all_reduce(times)
                    if tag!='math':
                        assert bool((t==rep+20).all())
                    if tag in ('math','serial','overlap'):assert torch.equal(z,ref)
                    if rank==0 and rep>=0:records.append(dict(kind=name,shape=shape,bytes=math.prod(shape)*2,
                            tag=tag,parts=len(parts),rep=rep,ms=times.cpu().tolist()))
            del parts,t
        if rank==0:
            OUT.write_text(json.dumps(dict(device=torch.npu.get_device_name(0),ids=ids,torch=str(torch.__version__),
                  backend=dist.get_backend(),warmup=3,repeat=13,records=records),indent=2)+'\n')
    finally:dist.destroy_process_group()

def audit(d):
    from math import prod
    assert len(set(d['ids']))==2 and d['backend']=='hccl'
    assert len(d['records'])==8*13
    for k,shape in SHAPES.items():
        for tag in (['send','parts','math','serial','overlap'] if k=='policy' else ['send']):
            a=[r for r in d['records'] if r['kind']==k and r['tag']==tag]
            assert all(len(r['ms'])==2 and r['shape']==shape and r['bytes']==prod(shape)*2 and r['parts']==(36 if tag=='parts' else 1) for r in a)
            assert {r['rep'] for r in a}==set(range(13))
            t=[max(r['ms']) for r in a]
            assert min(t)>0
            print(k,tag,prod(shape)*2,round(min(t),4),round(median(t),4),round(max(t),4))

if __name__=='__main__':
    if '--records' not in sys.argv:
        from torch.multiprocessing import spawn
        ids=[int(x) for x in sys.argv[1:]] or [2,3]
        assert len(ids)==len(set(ids))==2
        path=ROOT/f'.cache/follow/l30-{os.getpid()}'
        path.parent.mkdir(exist_ok=True,parents=True)
        spawn(worker,args=(ids,path),nprocs=2,join=True)
    audit(json.loads(OUT.read_text()))
