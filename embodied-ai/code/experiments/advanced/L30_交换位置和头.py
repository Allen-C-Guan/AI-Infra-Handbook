"""A 2-rank sequence/head transpose using HCCL and independently computed CPU reference."""
from pathlib import Path
import sys,json,os,datetime
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/advanced/L30-a2a.json'

def work(rank,ids,store):
    import torch,torch_npu
    import torch.distributed as dist
    dev='npu:'+str(ids[rank])
    torch.npu.set_device(dev)
    dist.init_process_group('hccl',init_method='file://'+str(store),rank=rank,world_size=2,timeout=datetime.timedelta(seconds=180))
    try:
        torch.manual_seed(913)
        s=96
        inputs=[torch.randn((s,n,16),dtype=torch.float32) for n in (8,2,2)]
        def attention(q,k,v):
            # 4 queries per KV head. Noncausal visual positions.
            k=k.repeat_interleave(4,dim=1)
            v=v.repeat_interleave(4,dim=1)
            p=(q.transpose(0,1)@k.permute(1,2,0)/4).softmax(-1)
            return (p@v.transpose(0,1)).transpose(0,1)
        ref=attention(*inputs)[rank*48:(rank+1)*48]
        local=[x.chunk(2,dim=0)[rank].contiguous().to(dev) for x in inputs]
        def swap(x,dim):
            t=torch.stack(x.chunk(2,dim=dim),dim=0).contiguous()
            y=torch.empty_like(t)
            dist.all_to_all_single(y,t)
            return y
        full=[swap(x,1).flatten(0,1) for x in local]
        partial=attention(*full)
        returned=swap(partial,0).cpu()
        expected=torch.cat(returned.unbind(0),dim=1)
        broken=torch.cat(returned.flip(0).unbind(0),dim=1)
        report=dict(local=[list(x.shape) for x in local],exchange=[list(x.shape) for x in full],
                result=list(expected.shape),max=float((ref-expected).abs().max()),
                wrong=float((ref-broken).abs().max()),
                remote_bytes=sum(x.numel()*x.element_size()//2 for x in local+[partial]))
        (ROOT/f'.cache/follow/L30-a2a-{rank}.json').write_text(json.dumps(report))
    finally:dist.destroy_process_group()

if __name__=='__main__':
    if '--records' not in sys.argv:
        from torch.multiprocessing import spawn
        ids=list(map(int,sys.argv[1:])) or [2,3]
        assert len(ids)==len(set(ids))==2
        f=ROOT/f'.cache/follow/l30-a2a-{os.getpid()}'
        f.parent.mkdir(parents=True,exist_ok=True)
        spawn(work,args=(ids,f),nprocs=2,join=True)
        result=dict(ids=ids,ranks=[json.loads((ROOT/f'.cache/follow/L30-a2a-{j}.json').read_text()) for j in range(2)])
        OUT.write_text(json.dumps(result,indent=2)+'\n')
    for v in json.loads(OUT.read_text())['ranks']:
        print(v)
        assert v['max']<1e-5 and v['wrong']>0.1 and v['remote_bytes']==30720
