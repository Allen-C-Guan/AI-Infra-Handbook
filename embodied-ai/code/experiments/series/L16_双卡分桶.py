"""Controlled two-rank HCCL broadcast comparison. Same payload, different bucket sizes."""
from pathlib import Path
import sys,os,statistics,json,datetime,time
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/series/L16.json'


def worker(rank,devices,store):
    import torch,torch_npu
    import torch.distributed as dist
    device=f'npu:{devices[rank]}'
    torch.npu.set_device(device)
    dist.init_process_group('hccl',init_method='file://'+str(store),rank=rank,world_size=2,
                             timeout=datetime.timedelta(seconds=180))
    results=[]
    try:
        n=4194304
        y=torch.arange(n,dtype=torch.float32,device=device)
        x=torch.empty_like(y)
        for rep in range(-2,9):
            sizes=[16,4,1,.25]
            if rep%2:sizes.reverse()
            for mib in sizes:
                target=y+rep
                if rank==0:x.copy_(target)
                else:x.fill_(-1234.)
                pieces=x.split(int(mib*1024**2/4))
                torch.npu.synchronize()
                dist.barrier()
                torch.npu.synchronize()
                t=time.perf_counter_ns()
                for p in pieces:dist.broadcast(p,src=0)
                torch.npu.synchronize()
                ms=(time.perf_counter_ns()-t)*1e-6
                dt=torch.tensor([ms],dtype=torch.float32,device=device)
                dist.all_reduce(dt,op=dist.ReduceOp.MAX)
                assert torch.equal(x,target)
                if rep>=0:results.append(dict(rep=rep,mib=mib,count=len(pieces),max_rank_ms=dt.item()))
        if rank==0:
            data=dict(devices=devices,torch=str(torch.__version__),model=torch.npu.get_device_name(devices[0]),
                      backend=dist.get_backend(),bytes=16777216,warmup=2,records=results)
            OUT.write_text(json.dumps(data,indent=2)+'\n')
    finally:
        dist.destroy_process_group()


def evaluate():
    d=json.loads(OUT.read_text())
    for mib in [16,4,1,.25]:
        rows=[r['max_rank_ms'] for r in d['records'] if r['mib']==mib]
        assert len(rows)==9 and min(rows)>0
        print('bucket',mib,min(rows),statistics.median(rows),max(rows),'effective GiB/s',.015625*1000/statistics.median(rows))


if __name__=='__main__':
    if '--records' not in sys.argv:
        from torch.multiprocessing import spawn
        ids=[int(x) for x in sys.argv[1:]] or [2,3]
        assert len(ids)==len(set(ids))==2
        store=ROOT/f'.cache/series/L16-{os.getpid()}'
        spawn(worker,args=(ids,store),nprocs=2,join=True)
    evaluate()
