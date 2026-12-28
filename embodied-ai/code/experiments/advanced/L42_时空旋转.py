"""Fixed vLLM-Omni source, selected rotary helpers only. No model weights."""
import ast,hashlib,json,math,statistics,sys,random,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'results/advanced/L42.json'
def selected(torch):
    name='vllm_omni/diffusion/models/cosmos3/transformer_cosmos3.py'
    src=ROOT/'.cache/follow/omni/src'/name
    blob=src.read_bytes()
    assert hashlib.sha256(blob).hexdigest()==json.loads((ROOT/'fixtures/advanced/omni.json').read_text())['files'][name]['sha256']
    pick={'compute_mrope_position_ids_vision','Qwen3VLTextRotaryEmbedding','_rotate_half','_apply_rotary_pos_emb'}
    nodes=[n for n in ast.parse(blob).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in pick]
    ctx={'torch':torch,'nn':torch.nn,'math':math}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(src),'exec'),ctx)
    return ctx
def axis(j):return j%3 if j<60 else 0
def tables(torch,pos):
    col=torch.arange(64)
    who=torch.tensor([axis(j) for j in range(64)])
    rate=1./(5_000_000.**(col.float()/64.))
    angle=pos[who].t().float()*rate
    return tuple(fn(torch.cat((angle,angle),1)).view(1,-1,1,128) for fn in (torch.cos,torch.sin))
def run():
    import torch,torch_npu
    torch.npu.set_device(0)
    torch.manual_seed(3142)
    rng=random.Random(3142)
    ctx=selected(torch)
    ids=ctx['compute_mrope_position_ids_vision']
    embed=ctx['Qwen3VLTextRotaryEmbedding'](head_dim=128,rope_theta=5_000_000.,mrope_section=[24,20,20])
    tiny,off=ids(6,2,3,7.5,fps=12,start_frame_offset=1,temporal_position_period=3)
    assert tiny[:,:18].equal(tiny[:,18:])
    p,_=ids(3,2,4,0,fps=24)
    c,s=embed(torch.tensor(0.),p[:,None])
    co,si=tables(torch,p)
    assert torch.allclose(c,co.squeeze(2)) and torch.allclose(s,si.squeeze(2))
    q,k=[torch.randn(1,24,h,128) for h in (2,2)]
    def pair(q,k,p):
        c,s=tables(torch,p)
        a,b=ctx['_apply_rotary_pos_emb'](q,k,c,s)
        return (a.transpose(1,2)@b.transpose(1,2).transpose(-1,-2))
    base=pair(q,k,p)
    shifted=p+torch.tensor([3,2,-1])[:,None]
    err=lambda a,b:(a-b).abs().max().item()
    tests=dict(shift=err(pair(q,k,shifted),base),swap=err(pair(q,k,p[[0,2,1]]),base))
    perm=torch.randperm(24)
    tests.update(joint=err(pair(q[:,perm],k[:,perm],p[:,perm]),base[:,:,perm][:,:,:,perm]),
                 wrong=err(pair(q[:,perm],k[:,perm],p),base[:,:,perm][:,:,:,perm]))
    a=q.npu().requires_grad_()
    cc,ss=co.npu(),si.npu()
    y=torch_npu.npu_rotary_mul(a,cc,ss,rotary_mode='half')
    g=torch.randn_like(y)
    back=torch.autograd.grad(y,a,g)[0]
    oracle=g*cc-ctx['_rotate_half'](g)*ss
    tests.update(grad=err(oracle,back),reverse=err(a,y*cc-ctx['_rotate_half'](y)*ss))
    rows=[]
    for t,h,w in [(3,2,4),(48,23,40)]:
        n=t*h*w
        coords,offset=ids(t,h,w,0,fps=24)
        x=torch.randn((1,n,8,128),device='npu',dtype=torch.bfloat16)
        c,s=embed(torch.tensor(0,dtype=x.dtype),coords[:,None])
        cc,ss=[v.unsqueeze(2).contiguous().npu() for v in (c,s)]
        buckets=[[j for j in range(64) if axis(j)==i] for i in range(3)]
        restore=torch.tensor(sum(buckets,[])).argsort().npu()
        idx=[v.long().npu() for v in coords]
        def compress(a):
            return [a[0,torch.arange(count)*st][:,bucket].contiguous().npu()
                    for count,st,bucket in zip((t,h,w),(h*w,w,1),buckets)]
        pc,ps=compress(c),compress(s)
        def gather(parts):
            f=torch.cat([part.index_select(0,i) for i,part in zip(idx,parts)],dim=1).index_select(1,restore)
            return torch.cat((f,f),1).view(1,n,1,128)
        assert torch.equal(gather(pc),cc) and torch.equal(gather(ps),ss)
        def raw():return x*cc+ctx['_rotate_half'](x)*ss
        def fused():return torch_npu.npu_rotary_mul(x,cc,ss,rotary_mode='half')
        def lookup():return torch_npu.npu_rotary_mul(x,gather(pc),gather(ps),rotary_mode='half')
        funcs=[('plain',raw),('fused',fused),('lookup',lookup)]
        ref=x.float()*cc.float()+ctx['_rotate_half'](x.float())*ss.float()
        results={}
        for key,f in funcs:
            for _ in range(4):f()
            torch.npu.synchronize()
            mem=torch.npu.memory_allocated()
            torch.npu.reset_peak_memory_stats()
            v=f()
            torch.npu.synchronize()
            delta=torch.npu.max_memory_allocated()-mem
            results[key]=dict(peak=delta,max_abs=err(v.float(),ref),us=[])
            del v
        for trial in range(9):
            rng.shuffle(funcs)
            for key,f in funcs:
                torch.npu.synchronize()
                start=time.perf_counter_ns()
                for _ in range(16):f()
                torch.npu.synchronize()
                results[key]['us'].append((time.perf_counter_ns()-start)/16000)
        rows.append(dict(shape=[t,h,w],expanded=c.numel()*4,small=sum(v.numel() for v in pc)*4,
                         idx=3*n*8+64*8,trials=results))
    return dict(device=torch.npu.get_device_name(0),timeline=tiny[0,::6].tolist(),offset=off,tests=tests,cases=rows)
def verify(d):
    test=d['tests']
    print(test,d['timeline'],d['offset'])
    assert d['timeline']==[9.5,11.5,13.5]*2 and d['offset']==14
    assert max(test[k] for k in ('shift','joint','reverse','grad'))<1e-4 and min(test[k] for k in ('wrong','swap'))>1.
    for r in d['cases']:
        t,h,w=r['shape']
        assert r['expanded']==t*h*w*128*4 and r['small']==4*(24*t+20*h+20*w)
        print(r['shape'],r['expanded'],r['small'],r['idx'])
        for k,v in r['trials'].items():
            print(k,statistics.median(v['us']),v['peak']/2**20,v['max_abs'])
            assert len(v['us'])==9 and v['max_abs']<=.05
if __name__=='__main__':
    saved='--records' in sys.argv
    d=json.loads(P.read_text()) if saved else run()
    verify(d)
    if not saved:P.write_text(json.dumps(d,indent=2)+'\n')
