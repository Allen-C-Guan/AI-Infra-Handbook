"""OFT profile at nested module boundaries. A separate trace from L19; cost is diagnostic."""
import gzip,hashlib,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/series'))
S=ROOT/'results/advanced'
BASE=ROOT/'.cache/follow/d01'
def run():
    import numpy as np
    import torch,torch_npu
    from rig import model
    torch.npu.set_device(0)
    torch.manual_seed(1840)
    net,report=model()
    assert not any(report.values())
    task=json.loads((ROOT/'results/series/libero/member0.json').read_text())['task']
    with np.load(ROOT/'data/rlinf/probe/obs0.npz') as obs:
        x=dict(task_descriptions=[task],states=torch.from_numpy(obs['states'][:1]),main_images=torch.from_numpy(obs['image'][:1]))
    BASE.mkdir(parents=True,exist_ok=True)
    os.chdir(BASE)
    stack={}
    modules={}
    handles=[]
    def watch(layer,label):
        def before(m,args,kw):
            span=torch.autograd.profiler.record_function('BOWL/'+label)
            span.__enter__()
            stack[label]=span
            def meta(t):
                return dict(shape=list(t.shape),stride=list(t.stride()),dtype=str(t.dtype),device=str(t.device))
            modules[label]=[meta(t) for t in [*args,*kw.values()] if torch.is_tensor(t)]
        def after(m,args,y):stack.pop(label).__exit__(None,None,None)
        handles.append(layer.register_forward_pre_hook(before,with_kwargs=True))
        handles.append(layer.register_forward_hook(after))
    watch(net.vision_backbone,'vision')
    watch(net.projector,'projection')
    watch(net.language_model,'backbone')
    watch(net.language_model.lm_head,'head')
    def once():
        torch.npu.synchronize()
        with torch.autograd.profiler.record_function('BOWL/request-0'):
            net.predict_action_batch(env_obs=x,do_sample=True,temperature=1.6,top_k=-1,calculate_values=False)
            torch.npu.synchronize()
    with torch.inference_mode():
        for _ in range(4):once()
        p=torch_npu.profiler
        exp=p._ExperimentalConfig(profiler_level=p.ProfilerLevel.Level1)
        with p.profile(activities=[p.ProfilerActivity.CPU,p.ProfilerActivity.NPU],record_shapes=True,
                experimental_config=exp,with_stack=False,profile_memory=False,
                schedule=p.schedule(wait=1,warmup=1,active=1,repeat=1),
                on_trace_ready=lambda event:event.export_chrome_trace(str(BASE/'profile.json'))) as prof:
            for i in range(3):
                once()
                prof.step()
    for h in handles:h.remove()
    raw=(BASE/'profile.json').read_bytes()
    (S/'L35-chrome.json.gz').write_bytes(gzip.compress(raw,mtime=0))
    return dict(device=torch.npu.get_device_name(0),torch=str(torch.__version__),sha256=hashlib.sha256(raw).hexdigest(),modules=modules)

if __name__=='__main__':
    saved='--records' in sys.argv
    target=S/'L35-input.json'
    data=json.loads(target.read_text()) if saved else run()
    print(data)
    assert data['modules']['head'][0]['shape']==[1,440,4096]
    assert data['sha256']==hashlib.sha256(gzip.decompress((S/'L35-chrome.json.gz').read_bytes())).hexdigest()
    if not saved:target.write_text(json.dumps(data,indent=2)+'\n')
