"""Selected π0.5 PhyAI methods on synthetic embeddings. No external server."""
from pathlib import Path
from types import SimpleNamespace
from statistics import median
from time import perf_counter_ns
import sys,json,ast,hashlib,random
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/advanced/L26.json'

def methods(torch):
    import __future__
    lock=json.loads((ROOT/'fixtures/advanced/phy.json').read_text())
    path='phyai/src/phyai/models/pi05/scheduler_pi05.py'
    src=(ROOT/'.cache/follow/phy/src'/path).read_bytes()
    assert hashlib.sha256(src).hexdigest()==lock['files'][path]['sha256']
    cls=next(c for c in ast.parse(src).body if isinstance(c,ast.ClassDef) and c.name=='PI05Scheduler')
    body=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in ('_validate','_validate_rollout','_bucket_n_per_sample','_pack_prefix')]
    namespace=dict(torch=torch)
    exec(compile(ast.Module(body=body,type_ignores=[]),'<pinned-phyai>','exec',flags=__future__.annotations.compiler_flag),namespace)
    a=type('Local',(),{n.name:namespace[n.name] for n in body})()
    a.max_batch_size=4
    a.num_images=2
    a.image_token_count=512
    a._lang_buckets=[16,48,112,200]
    a.cfg=SimpleNamespace(chunk_size=50,max_action_dim=32,num_inference_steps=10,tokenizer_max_length=200,vision=SimpleNamespace(image_size=224))
    a.model=SimpleNamespace(value_head=None)
    return a

def run(device):
    import torch
    a=methods(torch)
    req=SimpleNamespace(pixel_values=torch.zeros((2,2,3,224,224),device=device),
                   input_ids=torch.ones((2,200),dtype=torch.long,device=device),lang_lens=torch.tensor([20,45],device=device),
                   noise=None,step_noise=None,sigmas=torch.zeros(2,10,device=device),compute_values=False)
    a._validate(req)
    a._validate_rollout(req,2)
    failed=[]
    for field,value in [('pixel_values',req.pixel_values[:,:1]),('input_ids',req.input_ids[:,:128]),
                        ('sigmas',None),('step_noise',torch.zeros((2,9,50,32),device=device)),('compute_values',True)]:
        try:
            clone=SimpleNamespace(**{**vars(req),field:value})
            a._validate(clone)
            a._validate_rollout(clone,2)
        except ValueError:failed.append(field)
    torch.manual_seed(302)
    vis=torch.randn((4,512,256),dtype=torch.float32).to(device)
    vis[2:]=0.
    lang=torch.randn((4,200,256),dtype=torch.float32).to(device)
    def layout(lens,bucket=None):
        n=bucket or a._bucket_n_per_sample(max(lens))-512
        m=torch.arange(n,device=device)[None,:]<torch.tensor([*lens,0,0],device=device)[:,None]
        return SimpleNamespace(n_per_sample=512+n,lang_mask=m)
    ls=(20,45)
    small=layout(ls)
    large=layout(ls,200)
    pack=lambda l:a._pack_prefix(vis,lang,l).reshape(4,l.n_per_sample,256)
    x,y=pack(small),pack(large)
    assert torch.equal(x,y[:,:560])
    assert not y[:,560:].count_nonzero().item()
    wrong=pack(layout(ls[::-1]))
    erroneous=int(((wrong-x).abs().sum(-1)>0).sum().item())
    m=dict(failed=failed,small=list(x.shape),large=list(y.shape),useful=sum(ls)+2*512,
           incorrect_positions=erroneous,buckets=[a._bucket_n_per_sample(t) for t in (16,17,49,113)])
    if device.startswith('npu'):
        funcs=dict(maximum=lambda:pack(large),bucket=lambda:pack(small),recreate=lambda:pack(layout(ls)))
        samples={k:[] for k in funcs}
        rng=random.Random(777)
        for f in funcs.values():
            for _ in range(10):f()
        for _ in range(23):
            order=list(funcs)
            rng.shuffle(order)
            for k in order:
                torch.npu.synchronize()
                start=perf_counter_ns()
                for j in range(30):funcs[k]()
                torch.npu.synchronize()
                samples[k].append((perf_counter_ns()-start)/30000)
        m.update(samples_us=samples,median_us={k:median(v) for k,v in samples.items()})
    return m

if __name__=='__main__':
    saved='--records' in sys.argv
    d=json.loads(OUT.read_text()) if saved else {k:run(k) for k in (['cpu','npu:0'] if '--npu' in sys.argv else ['cpu'])}
    for k,v in d.items():
        assert v['incorrect_positions']==50 and v['useful']==1089 and v['buckets']==[528,560,624,712]
        assert v['failed']==['pixel_values','input_ids','sigmas','step_noise','compute_values']
        assert v['small']==[4,560,256] and v['large']==[4,712,256]
        for name,t in v.get('samples_us',{}).items():
            assert min(t)>0 and len(t)==23 and median(t)==v['median_us'][name]
        print(k,{a:b for a,b in v.items() if a!='samples_us'})
    if not saved:OUT.write_text(json.dumps(d,indent=2)+'\n')
