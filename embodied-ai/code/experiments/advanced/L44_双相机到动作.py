"""Public episode 1283, two cameras. Identical image bytes, same state and noise for every path."""
from pathlib import Path
import sys,hashlib,time,statistics,random,json
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments'))
P=ROOT/'results/advanced/L44.json'
def digest(i,j):return hashlib.sha256((ROOT/f'fixtures/control/{j}-{i}.png').read_bytes()).hexdigest()
def run():
    from smol import torch,build,inputs,np,Image
    from torch.nn import functional as F
    dev='npu:0'
    torch.manual_seed(3144)
    net=build(dev)
    noise=torch.randn(1,net.config.chunk_size,net.config.max_action_dim).to(dev)
    assert net.config.chunk_size==50
    def image(i,j):
        return torch.from_numpy(np.asarray(Image.open(ROOT/f'fixtures/control/{j}-{i}.png')).copy())
    def err(a,b):
        t=(a.float()-b.float()).abs()
        return dict(max_abs=t.max().item(),mae=t.mean().item(),neq=(t!=0).sum().item())
    def bench(fns):
        def sync():torch.npu.synchronize()
        rng=random.Random(3144)
        items=list(fns)
        rec={n:[] for n in items}
        for key,fn in fns.items():
            for _ in range(4):fn()
        for i in range(9):
            rng.shuffle(items)
            for name in items:
                sync()
                start=time.perf_counter_ns()
                for _ in range(20):fns[name]()
                sync()
                rec[name].append((time.perf_counter_ns()-start)/20000)
        return rec
    rows=[]
    with torch.inference_mode():
        const=torch.tensor(-1.,device=dev)
        for i in (0,55,104,134):
            print('frame',i,flush=True)
            batch=inputs(net,dev,i)
            src=torch.stack([image(i,j) for j in (0,1)])
            assert list(src.shape)==[2,256,256,3]
            gpu=src.to(dev)
            base=gpu.permute(0,3,1,2).contiguous()
            def resize(x,align=False):
                return F.interpolate(x,size=(512,512),mode='bilinear',align_corners=align)
            def plain(buf):
                return torch.cat([resize(im.unsqueeze(0).float()/255.)*2.-1. for im in buf],dim=0)
            hw=gpu.permute(0,3,1,2)
            def separate():return resize(hw.float()/255.)*2.-1.
            def pair(buf):
                return torch.add(const,resize(buf.float()/255.),alpha=2.)
            def fromhost():
                return pair(src.to(dev).permute(0,3,1,2).contiguous())
            def slow():
                return pair(base.cpu().to(dev))
            def act(images,masks):
                def supply(batch):return [z[None] for z in images],masks
                net.prepare_images=supply
                try:return net.predict_action_chunk(dict(batch),noise=noise.clone())
                finally:del net.prepare_images
            gold,masks=net.prepare_images(batch)
            target=torch.cat(gold,0)
            ref_action=net.predict_action_chunk(dict(batch),noise=noise.clone())
            assert torch.equal(act(target,masks),ref_action)
            def features(z):
                return torch.cat([net.model.vlm_with_expert.embed_image(im[None]) for im in z],1)
            ft=features(target)
            alts=dict(serial=plain(hw),separate=separate(),plain=plain(base),pair=pair(base),nhwc=pair(gpu.permute(0,3,1,2)),
                earlier=resize(base.float()*(2./255.)-1.),
                quant=resize(base.float()).round().clamp(0,255).div(255.)*2.-1.,
                corners=resize(base.float()/255.,True)*2.-1.,
                bgr=pair(base.flip(1)),crop=resize(base[:,:,4:-4,4:-4].float()/255.)*2.-1.,
                swap=target.flip(0))
            if i==55:
                times=bench(dict(serial=lambda:plain(hw),separate=separate,plain=lambda:plain(base),pair=lambda:pair(base),nhwc=lambda:pair(gpu.permute(0,3,1,2)),
                    fromhost=fromhost,roundtrip=slow))
            r=dict(index=i,strides=[list(hw.stride()),list(base.stride()),list(batch['observation.images.camera1'].stride())],source=[digest(i,j) for j in (0,1)],feat=list(ft.shape),act=list(ref_action.shape),tests={})
            for key,out in alts.items():
                result=act(out,masks)
                r['tests'][key]=dict(pixel=err(out,target),feature=err(features(out),ft),
                                    action=err(result,ref_action),first=err(result[:,0],ref_action[:,0]))
            print(r['tests']['pair'],flush=True)
            rows.append(r)
    return dict(device=torch.npu.get_device_name(0),timings=times,rows=rows)
def check(d):
    assert [r['index'] for r in d['rows']]==[0,55,104,134]
    for r in d['rows']:
        assert r['source']==[digest(r['index'],j) for j in (0,1)] and r['feat']==[1,128,960]
        assert all(r['tests'][k]['pixel']['neq']>0 for k in ('swap','crop','bgr'))
    for k in d['rows'][0]['tests']:
        print(k,*[round(max(r['tests'][k][field]['max_abs'] for r in d['rows']),9) for field in ('pixel','feature','action','first')])
    print({k:round(statistics.median(s),3) for k,s in d['timings'].items()})
if __name__=='__main__':
    saved='--records' in sys.argv
    d=json.loads(P.read_text()) if saved else run()
    check(d)
    if not saved:P.write_text(json.dumps(d,indent=2)+'\n')
