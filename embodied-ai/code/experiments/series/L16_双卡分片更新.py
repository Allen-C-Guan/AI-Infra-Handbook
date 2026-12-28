"""2-rank FP32 FSDP FULL_SHARD reference check. Synthetic vector task; not a VLA."""
import json,sys,os,datetime
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/series/L16-fsdp.json'


def rank_step(rank,ids,path):
    import torch,torch_npu
    from torch import nn
    import torch.distributed as dist
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP,ShardingStrategy
    d=torch.device(f'npu:{ids[rank]}')
    torch.npu.set_device(d)
    dist.init_process_group('hccl',init_method='file://'+str(path),rank=rank,world_size=2,timeout=datetime.timedelta(seconds=150))
    try:
        torch.manual_seed(1602)
        torch.set_num_threads(1)
        def make():return nn.Sequential(nn.Linear(32,64,bias=False),nn.Tanh(),nn.Linear(64,8,bias=False))
        ref=make().to(d)
        x=torch.randn(16,32).to(d)
        y=torch.randn(16,8).to(d)
        base=make().to(d)
        base.load_state_dict(ref.state_dict())
        full=sum(p.numel() for p in base.parameters())
        fs=FSDP(base,sharding_strategy=ShardingStrategy.FULL_SHARD,device_id=d,use_orig_params=False)
        local=sum(p.numel() for p in fs.parameters())
        opt_ref=torch.optim.SGD(ref.parameters(),lr=.05)
        loss=(ref(x)-y).square().mean()
        loss.backward()
        opt_ref.step()
        opt=torch.optim.SGD(fs.parameters(),lr=.05)
        for local_rank in (0,1):
            l=rank*8+local_rank*4
            from contextlib import nullcontext
            with (fs.no_sync() if local_rank==0 else nullcontext()):
                part=(fs(x[l:l+4])-y[l:l+4]).square().mean()
                (part/2).backward()
        opt.step()
        with FSDP.summon_full_params(fs,writeback=False):
            errors=[float((a-b).abs().max()) for a,b in zip(fs.module.parameters(),ref.parameters(),strict=True)]
        with torch.no_grad():
            forward_max=float((fs(x)-ref(x)).abs().max())
        report=dict(rank=rank,full=full,sharded=local,loss=float(loss.detach()),param_err=errors,outputs_max=forward_max)
        print(report,flush=True)
        assert local*2==full and max(errors)<2e-5 and forward_max<2e-5
        (ROOT/f'.cache/series/fsdp-{rank}.json').write_text(json.dumps(report))
    finally:dist.destroy_process_group()


if __name__=='__main__':
    if '--records' not in sys.argv:
        from torch.multiprocessing import spawn
        ids=[int(x) for x in sys.argv[1:]] or [2,3]
        assert len(ids)==len(set(ids))==2
        spawn(rank_step,args=(ids,ROOT/f'.cache/series/fsdp-{os.getpid()}'),nprocs=2,join=True)
        info=[json.loads((ROOT/f'.cache/series/fsdp-{n}.json').read_text()) for n in range(2)]
        OUT.write_text(json.dumps(dict(ids=ids,ranks=info),indent=2)+'\n')
    for r in json.loads(OUT.read_text())['ranks']:
        assert r['sharded']*2==r['full'] and max(r['param_err']+[r['outputs_max']])<2e-5
