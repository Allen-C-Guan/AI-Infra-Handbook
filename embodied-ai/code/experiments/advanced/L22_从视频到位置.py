"""Exact shape ledger and small-tensor tests of pinned vLLM-Omni functions. No model is loaded."""
from pathlib import Path
from types import SimpleNamespace
import sys,math,json,ast,hashlib
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/advanced/L22.json'
LOCK=ROOT/'fixtures/advanced'
CFG=json.loads((LOCK/'cosmos-specs.json').read_text())

def ledger(kind,t,h,w,p,a=0):
    s=CFG[kind]['vae']['fields']
    c=CFG[kind]['transformer']['fields']
    scale=s['scale_factor_spatial']
    r=s['scale_factor_temporal']
    patch=c['latent_patch_size']
    assert h%scale==0 and w%scale==0 and t>=1
    if a:
        assert c['action_gen'] and t in (a,a+1)
        effective=t
    else:
        effective=1+math.ceil((t-1)/r)*r
    lt,lh,lw=(effective-1)//r+1,h//scale,w//scale
    hg,wg=math.ceil(lh/patch),math.ceil(lw/patch)
    j=lt*hg*wg+a
    width=c['latent_channel']*patch**2
    assert c['patch_latent_dim']==width
    n=c['num_attention_heads']
    d=c['head_dim']
    pairs=j*(p+j)
    kv=2*p*c['num_hidden_layers']*c['num_key_value_heads']*d*2
    return dict(request=[t,h,w],effective=effective,latent=[lt,lh,lw],grid=[lt,hg,wg],
                channels=c['latent_channel'],raw_width=width,action_positions=a,condition=p,gen=j,
                pairs=pairs,dense_score_bytes=2*pairs*n,one_pass_attention_flops=4*pairs*n*d,
                one_hidden_bytes=j*c['hidden_size']*2,condition_kv_bytes=kv)

def pin(name):
    import torch,torch.nn.functional as F
    info=json.loads((LOCK/'omni.json').read_text())
    base='vllm_omni/diffusion/models/cosmos3/'
    paths={'_ceil_video_num_frames':'pipeline_cosmos3',
           '_pad_to_patch_size':'transformer_cosmos3','patchify':'transformer_cosmos3','unpatchify':'transformer_cosmos3',
           'vision_condition_indexes':'action','action_condition_indexes':'action','action_start_frame_offset':'action',
           'normalize_action_mode':'action'}
    file=base+paths[name]+'.py'
    b=(ROOT/'.cache/follow/omni/src'/file).read_bytes()
    assert hashlib.sha256(b).hexdigest()==info['files'][file]['sha256']
    nodes=[n for n in ast.walk(ast.parse(b)) if isinstance(n,ast.FunctionDef) and n.name==name]
    assert len(nodes)==1 and not nodes[0].decorator_list
    ns={'torch':torch,'F':F,'math':math,'Any':object}
    if paths[name]=='action':
        names=['policy','inverse_dynamics','forward_dynamics']
        ns['ACTION_MODES']=set(names)
        for x in names:ns['ACTION_MODE_'+x.upper()]=x
        if name!='normalize_action_mode':ns['normalize_action_mode']=pin('normalize_action_mode')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),file,'exec'),ns)
    return ns[name]

def measure(device):
    import torch
    from types import MethodType
    parts={n:pin(n) for n in ('_pad_to_patch_size','patchify','unpatchify')}
    model=SimpleNamespace(latent_patch_size=2,latent_channel_size=48)
    for k,f in parts.items():setattr(model,k,MethodType(f,model))
    a=torch.arange(48*3*5*8,dtype=torch.float32).view(1,48,3,5,8).to(device)
    z=model.patchify(a,3,5,8)
    b=model.unpatchify(z,3,5,8)
    assert torch.equal(a,b) and (z[:,8,96:]==0).all()
    wrong=model.unpatchify(z.view(1,3,3,4,192).transpose(2,3).reshape(z.shape),3,5,8)
    err=(a-wrong).abs().max().item()
    # Eight query/key positions. Prefix 3, suffix 5. Prefix queries must not read suffix values.
    p,j=3,5
    mask=torch.ones(p+j,p+j,dtype=torch.bool)
    mask[:p]=torch.ones(p,p+j,dtype=torch.bool).tril()
    mask=mask.to(device)
    d=4
    t=torch.arange((p+j)*d,dtype=torch.float32).view(-1,d).to(device)/32
    def attend(q,k,v,m):
        return ((q@k.T/math.sqrt(d)).masked_fill(~m,-torch.inf)).softmax(-1)@v
    ref=attend(t,t,t,mask)
    altered=t.clone()
    altered[-1]+=1
    leak=attend(t,t,altered,torch.ones_like(mask))
    safe=attend(t,t,altered,mask)
    split=attend(t[p:],t,t,mask[p:])
    return dict(tokens=list(z.shape),restored=torch.equal(a,b),wrong_max=err,pairs=int(mask.sum()),
                split_max=(split-ref[p:]).abs().max().item(),safe_prefix=(safe[:p]-ref[:p]).abs().max().item(),
                altered_suffix=(safe[p:]-ref[p:]).abs().max().item(),leak=(leak[:p]-attend(t,t,t,torch.ones_like(mask))[:p]).abs().max().item())

def contracts():
    r=pin('_ceil_video_num_frames')
    act=pin('action_condition_indexes')
    vis=pin('vision_condition_indexes')
    offset=pin('action_start_frame_offset')
    modes={m:[vis(m,17,4),act(m,16)] for m in ['policy','forward_dynamics','inverse_dynamics']}
    try:offset('policy',15,17)
    except ValueError:pass
    else:raise AssertionError('length mismatch accepted')
    return dict(rounded=[r(n,4) for n in [1,2,17,18,188,189,190]],modes=modes,offsets=[offset('policy',i,17) for i in (16,17)])

if __name__=='__main__':
    frozen='--records' in sys.argv
    old=json.loads(OUT.read_text()) if frozen else {}
    examples=dict(video=ledger('video',189,720,1280,4096),next=ledger('video',190,720,1280,4096),
                  lower=ledger('video',189,704,1280,4096),short=ledger('policy',17,192,320,2048,16))
    meta=old['components'] if frozen else contracts()
    devices=old['tests'] if frozen else {d:measure(d) for d in (['cpu','npu:0'] if '--npu' in sys.argv else ['cpu'])}
    assert meta['rounded']==[1,5,17,21,189,189,193] and meta['offsets']==[1,0]
    assert meta['modes']=={'policy':[[0],[]],'forward_dynamics':[[0],list(range(16))],'inverse_dynamics':[list(range(5)),[]]}
    assert examples['video']['grid']==[48,23,40] and examples['short']['gen']==316
    for r in devices.values():
        assert r['tokens']==[1,36,192] and r['restored'] and r['wrong_max']>1
        assert r['pairs']==46 and r['safe_prefix']==0 and r['split_max']<1e-5 and min(r['altered_suffix'],r['leak'])>0
    result=dict(ledger=examples,components=meta,tests=devices)
    if frozen:assert result==old
    else:OUT.write_text(json.dumps(result,indent=2)+'\n')
    print(examples['video'],examples['short'],devices)
