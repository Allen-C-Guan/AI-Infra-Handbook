"""One locked causal block and an independent streaming convolution. Values are exact BF16 integers."""
from pathlib import Path
import ast,sys,hashlib,json,time,statistics,random,math
ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'results/advanced/L43.json'
def module(torch):
    path='src/diffusers/models/autoencoders/autoencoder_kl_wan.py'
    b=(ROOT/'.cache/follow/diff/src'/path).read_bytes()
    assert hashlib.sha256(b).hexdigest()==json.loads((ROOT/'fixtures/advanced/diff.json').read_text())['files'][path]['sha256']
    parts=[n for n in ast.parse(b).body if isinstance(n,ast.ClassDef) and n.name in ['WanCausalConv3d','WanRMS_norm']]
    ctx=dict(torch=torch,nn=torch.nn,F=torch.nn.functional)
    exec(compile(ast.Module(body=parts,type_ignores=[]),path,'exec'),ctx)
    return ctx
def schedule(chunks,stride):
    a=0
    rows=[]
    for n in chunks:
        offset=(-a)%stride
        rows.append(list(range(a+offset,a+n,stride)))
        a+=n
    return rows
def run():
    import torch,torch_npu
    from torch.nn import functional as F
    torch.npu.set_device(0)
    torch.manual_seed(3143)
    code=module(torch)
    conv=code['WanCausalConv3d'](1,1,(3,1,1),padding=(1,0,0))
    conv.bias.data.zero_()
    conv.weight.data.copy_(torch.tensor([1.,2.,4.]).view(1,1,3,1,1))
    a=torch.arange(1,14,dtype=torch.float32).view(1,1,13,1,1)
    pieces=[1,4,4,4]
    def join(mode):
        hist=None
        v=[]
        for part in a.split(pieces,dim=2):
            past=None if mode=='drop' else hist
            if mode=='short' and past is not None:past=past[:,:,-1:]
            v.extend(conv(part,past).flatten().tolist())
            hist=(part if hist is None else torch.cat((hist,part),2))[:,:,-2:].clone()
        return v
    ref=conv(a).flatten().tolist()
    assert ref==join('ok')
    norm=code['WanRMS_norm'](2,images=False)
    arr=torch.randn(1,2,13,3,5)
    delta=(norm(arr)-torch.cat([norm(p) for p in arr.split(pieces,dim=2)],dim=2)).abs().max().item()
    # stride 2, causal, right endpoints at even input indices
    chunks=[3,4,2,4]
    schedule_ok=schedule(chunks,2)
    ticks=[]
    shifted=[]
    for labels in schedule_ok:
        ticks.extend(labels)
        shifted.extend([r if r<3 else r-1 for r in labels])
    def local(mode):
        parts=[]
        hist=a[:,:,:0]
        start=0
        for part in a.split(chunks,dim=2):
            buf=F.pad(torch.cat([hist,part],2),(0,0,0,0,2-hist.shape[2],0))
            off=(-start)%2 if mode=='right' else 0
            parts.extend(F.conv3d(buf[:,:,off:],conv.weight,stride=(2,1,1)).flatten().tolist())
            hist=buf[:,:,-2:]
            start+=part.size(2)
        return parts
    assert local('right')==ref[::2] and local('wrong')==[ref[i] for i in shifted]
    seam=dict(whole=ref,reset=join('drop'),short=join('short'),norm=delta,chunks=chunks,
              schedule=schedule_ok,misaligned=shifted,sampled=local('right'),shift_values=local('wrong'))
    device='npu'
    rng=random.Random(3143)
    rows=[]
    for frames,height in [(9,32),(33,64)]:
        C=8
        x,w=[torch.randint(-1,2,size).float() for size in ((1,C,frames,height,height),(16,C,3,3,3))]
        expected=F.conv3d(F.pad(x,(1,1,1,1,2,0)),w)
        x,w=x.bfloat16().npu(),w.bfloat16().npu()
        def direct(u):return F.conv3d(F.pad(u,(1,1,1,1,2,0)),w)
        def unfold():
            buf=F.pad(x,(1,1,1,1,2,0))
            a=buf.unfold(2,3,1).unfold(3,3,1).unfold(4,3,1)
            col=a.permute(0,2,3,4,1,5,6,7).reshape(-1,C*27)
            y=col@w.reshape(16,-1).t()
            return y.view(1,frames,height,height,16).permute(0,4,1,2,3).contiguous()
        def slices():
            buf=F.pad(x,(0,0,0,0,2,0)).transpose(1,2)[0].contiguous()
            val=F.conv2d(buf[:frames],w[:,:,0].contiguous(),padding=1)
            for i in [1,2]:val=val+F.conv2d(buf[i:i+frames],w[:,:,i].contiguous(),padding=1)
            return val.unsqueeze(0).transpose(1,2).contiguous()
        def stream():
            hist=x[:,:,:0]
            out=torch.empty((1,16,frames,height,height),device=device,dtype=x.dtype)
            pos=0
            for part in x.split(4,dim=2):
                buf=F.pad(torch.cat((hist,part),dim=2),(1,1,1,1,2-hist.shape[2],0))
                out[:,:,pos:pos+part.shape[2]]=F.conv3d(buf,w)
                hist=buf[:,:,-2:,1:-1,1:-1].clone()
                pos+=part.shape[2]
            return out
        paths=[('direct',lambda:direct(x)),('unfold',unfold),('slice',slices),('stream',stream)]
        values={}
        for name,f in paths:
            for _ in range(3):f()
            torch.npu.synchronize()
            torch.npu.reset_peak_memory_stats()
            old=torch.npu.memory_allocated()
            v=f()
            torch.npu.synchronize()
            delta=torch.npu.max_memory_allocated()-old
            err=(v.cpu().float()-expected).abs().max().item()
            print(name,frames,delta,err,flush=True)
            assert err==0
            del v
            values[name]=dict(peak=delta,error=err,us=[])
        for i in range(7):
            rng.shuffle(paths)
            for name,f in paths:
                torch.npu.synchronize()
                t=time.perf_counter_ns()
                for j in range(6):f()
                torch.npu.synchronize()
                values[name]['us'].append((time.perf_counter_ns()-t)/6000)
        rows.append(dict(shape=list(x.shape),out=list(expected.shape),paths=values))
    return dict(device=torch.npu.get_device_name(0),seam=seam,rows=rows)
def check(d):
    s=d['seam']
    def formula(x):
        return [4*v+(2*x[i-1] if i else 0)+(x[i-2] if i>=2 else 0) for i,v in enumerate(x)]
    assert s['whole']==formula(list(range(1,14))) and s['norm']<1e-6
    assert s['reset']==sum([formula(list(range(a,b))) for a,b in [(1,2),(2,6),(6,10),(10,14)]],[])
    assert schedule(s['chunks'],2)==s['schedule']
    assert s['sampled']==s['whole'][::2] and s['shift_values']==[s['whole'][i] for i in s['misaligned']]
    assert s['sampled']!=s['shift_values'] and s['short']!=s['whole']
    print(s)
    for row in d['rows']:
        assert row['out']==[1,16,*row['shape'][2:]]
        for name,item in row['paths'].items():
            assert len(item['us'])==7 and item['peak']>0 and item['error']==0
            print(row['shape'][2],name,round(statistics.median(item['us']),3),round(item['peak']/2**20,3))
if __name__=='__main__':
    saved='--records' in sys.argv
    d=json.loads(P.read_text()) if saved else run()
    check(d)
    if not saved:P.write_text(json.dumps(d,indent=2)+'\n')
