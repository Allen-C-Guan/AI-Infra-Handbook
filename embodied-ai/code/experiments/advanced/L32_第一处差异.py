"""A controlled residual + Gemma-style RMSNorm migration and ACL graph replay. No engine is started by this script."""
from pathlib import Path
from time import perf_counter_ns as clock
from statistics import median
import json,sys,hashlib,ast,random,__future__,math
from types import SimpleNamespace as Obj
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/advanced/L32.json'

def method():
    key='vllm_ascend/ops/layernorm.py'
    p=ROOT/'.cache/follow/ascent/src'/key
    meta=json.loads((ROOT/'fixtures/advanced/ascent.json').read_text())
    assert hashlib.sha256(p.read_bytes()).hexdigest()==meta['files'][key]['sha256']
    cls=next(n for n in ast.parse(p.read_bytes()).body if isinstance(n,ast.ClassDef) and n.name=='AscendGemmaRMSNorm')
    f=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='forward_oot')
    env={}
    exec(compile(ast.Module(body=[f],type_ignores=[]),key,'exec',flags=__future__.annotations.compiler_flag),env)
    return env['forward_oot']

def measure():
    import torch,torch_npu
    torch.npu.set_device(0)
    torch.manual_seed(325)
    ops=method()
    sync=torch.npu.synchronize
    with torch.inference_mode():
        rows=[]
        for dtype in [torch.float32,torch.bfloat16]:
            for scale in [1.,.0001]:
                x=(torch.randn(50,768)*scale).to(dtype)
                r=(torch.randn_like(x)*scale).to(dtype)
                w=(torch.randn(768)*.1).to(dtype)
                obj=Obj(weight=w.npu(),variance_epsilon=1e-6)
                xf,rf=x.npu(),r.npu()
                vx=x.double()+r.double()
                ref=(vx*(vx.square().mean(-1,keepdim=True)+1e-6).rsqrt()*(1+w.double()))
                result,skip=ops(obj,xf,rf)
                wrong=torch_npu.npu_add_rms_norm(xf,rf,obj.weight,1e-6)[0]
                eps=torch_npu.npu_add_rms_norm(xf,rf,1+obj.weight,1e-4)[0]
                proj=torch.randn(768,7)/math.sqrt(768)
                def diff(q):
                    test=q.cpu().double()
                    y=(test-ref).abs()
                    return dict(max=y.max().item(),mae=y.mean().item(),out_max=((test-ref)@proj.double()).abs().max().item())
                rows.append(dict(dtype=str(dtype),scale=scale,residual_max=(skip.cpu().double()-vx).abs().max().item(),
                                 typed=diff(result),offset_missing=diff(wrong),epsilon=diff(eps)))
        x,r,w=[torch.randn(*shape).to(dtype=torch.float32,device='npu:0') for shape in [(64,768),(64,768),(768,)]]
        static=x.clone()
        op=lambda u:torch_npu.npu_add_rms_norm(u,r,1+w,1e-6)[0]
        stream=torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            for _ in range(6):op(static)
        sync()
        graph=torch.npu.NPUGraph()
        t=clock()
        with torch.npu.graph(graph,stream=stream):cached=op(static)
        sync()
        create=(clock()-t)/1e6
        def replay(value,res=r):
            if value.shape!=res.shape:raise ValueError('residual shape')
            if value.shape!=static.shape:return torch_npu.npu_add_rms_norm(value,res,1+w,1e-6)[0]
            if res is not r:r.copy_(res)
            static.copy_(value)
            graph.replay()
            return cached.clone()
        a=replay(x)
        b=replay(-x)
        sync()
        stale=(a-op(-x)).abs().max().item()
        ab_err=[(a-op(x)).abs().max().item(),(b-op(-x)).abs().max().item()]
        sizes=[]
        for n in (1,50,64,65):
            u=torch.randn(n,768,device='npu:0')
            res=torch.randn_like(u)
            if n==1:
                try:replay(u,r)
                except ValueError:pass
                else:raise AssertionError('invalid residual')
            truth=torch_npu.npu_add_rms_norm(u,res,1+w,1e-6)[0]
            sizes.append(dict(n=n,used='replay' if n==64 else 'eager',err=(truth-replay(u,res)).abs().max().item()))
        tests={'eager':[],'replay':[]}
        rng=random.Random(17)
        for j in range(-3,17):
            opts=list(tests)
            rng.shuffle(opts)
            for k in opts:
                f=op if k=='eager' else replay
                sync()
                begin=clock()
                for _ in range(50):f(x)
                sync()
                if j>=0:tests[k].append((clock()-begin)/50000)
        return dict(device=torch.npu.get_device_name(0),torch=str(torch.__version__),extension=str(torch_npu.__version__),
            cases=rows,capture_ms=create,ab_err=ab_err,
            stale=stale,shape_test=sizes,group_us=tests)

if __name__=='__main__':
    frozen='--records' in sys.argv
    d=json.loads(OUT.read_text()) if frozen else measure()
    print(d['cases'])
    print({k:v for k,v in d.items() if k not in ['cases','group_us']}, {k:median(v) for k,v in d['group_us'].items()})
    assert all(r['typed']['max']<r['offset_missing']['max'] for r in d['cases'])
    assert max(d['ab_err'])<1e-5 and d['stale']>1 and max(s['err'] for s in d['shape_test'])<1e-5
    assert all(len(r)==17 and min(r)>0 for r in d['group_us'].values())
    if not frozen:OUT.write_text(json.dumps(d,indent=2)+'\n')
