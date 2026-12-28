"""Local replay through the genuine RLinf bucket and patch code; no network timing."""
from pathlib import Path
import asyncio,json,sys
OUT=Path(__file__).resolve().parents[2]/'results/series/L14.json'


async def replay():
    import torch
    from torch import nn
    from rlinf.hybrid_engines.weight_syncer.bucket_syncer import BucketWeightSyncer
    from rlinf.hybrid_engines.weight_syncer.patch_syncer import PatchWeightSyncer
    def model(x):
        m=nn.Sequential(nn.Linear(16,16,bias=False),nn.Linear(16,16,bias=False))
        with torch.no_grad():
            for layer in m:
                layer.weight.copy_(x*torch.eye(16))
        return m
    def read(m):
        with torch.no_grad():return float(m(torch.ones(1,16))[0,0])
    async def buckets(instant,fail):
        src=model(2)
        dst=model(1)
        sync=BucketWeightSyncer(bucket_size=1024,bucket_dtype=None,bucket_device='cpu',
                                load_instant=instant)
        queue=[]
        views=[]
        async def send(bucket):
            queue.append({k:t.detach().clone() for k,t in bucket.items()})
        async def recv():
            views.append(read(dst))
            if len(views)==2 and fail:raise ConnectionError("injected loss of bucket two")
            return queue.pop(0)
        await sync.init_sender(src.state_dict(),list(src.state_dict()),send)
        await sync.sync(src.state_dict(),send,5)
        assert len(queue)==2
        try:version=await sync.apply(dst,recv)
        except ConnectionError:version=None
        views.append(read(dst))
        return dict(version=version,probe=views)
    cases={f'{kind}_{state}':await buckets(kind=='instant',state=='cut')
           for kind in ('instant','staged') for state in ('ok','cut')}
    torch.npu.set_device(1)
    left,right=model(1).to("npu:1"),model(1).to("npu:1")
    a=PatchWeightSyncer(snapshot_device='cpu',transport_device="npu:1",init_sync_enabled=False)
    b=PatchWeightSyncer(snapshot_device='cpu',transport_device="npu:1",init_sync_enabled=False)
    queue=asyncio.Queue()
    back=asyncio.Queue()
    await b.init_receiver(right.state_dict(),queue.get,back.put)
    await a.init_sender(left.state_dict(),list(left.state_dict()),queue.put,back.get)
    diffs=[]
    for version,n in enumerate([0,1,16,256,512],1):
        with torch.no_grad():
            for idx,v in enumerate(left.parameters()):
                v.view(-1)[:max(0,n-256*idx)]+=1
        payload=[]
        async def record(msg):
            payload.append(sum(t.numel()*t.element_size() for t in msg.tensors()))
            await queue.put(msg)
        await a.sync(left.state_dict(),record,version)
        applied=await b.apply(right,queue.get)
        assert applied==version
        assert all(torch.equal(x,y) for x,y in zip(left.parameters(),right.parameters(),strict=True))
        diffs.append(dict(version=applied,changed=n,payload_tensor_bytes=sum(payload)))
    return dict(bucket=cases,patch=diffs)


if __name__=='__main__':
    records='--records' in sys.argv
    data=json.loads(OUT.read_text()) if records else asyncio.run(replay())
    assert data['bucket']['instant_cut']['probe']==[1,2,2]
    assert data['bucket']['instant_ok']['probe']==[1,2,4]
    assert data['bucket']['staged_cut']['probe']==[1,1,1]
    assert data['bucket']['staged_ok']['probe']==[1,1,4]
    assert [d['version'] for d in data['patch']]==list(range(1,6))
    if not records:OUT.write_text(json.dumps(data,indent=2)+'\n')
    print(data)
