"""Pinned PhyAI transition math + RLinf selection, using a constant velocity probe."""
from pathlib import Path
from types import SimpleNamespace
import ast,hashlib,json,math,os,sys,__future__
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/advanced/L26-transition.json'

def method(file,digest,name,torch):
    data=file.read_bytes()
    assert hashlib.sha256(data).hexdigest()==digest
    f,=[node for node in ast.walk(ast.parse(data)) if isinstance(node,ast.FunctionDef) and node.name==name]
    # Direct function calls: skip only runtime phase and descriptor decorators.
    f.decorator_list=[]
    ns={'torch':torch}
    exec(compile(ast.Module(body=[f],type_ignores=[]),str(file),'exec',flags=__future__.annotations.compiler_flag),ns)
    return ns[name]

def run(d):
    import torch
    if d!='cpu':import torch_npu
    file='phyai/src/phyai/models/pi05/model_runner_pi05.py'
    f=method(ROOT/'.cache/follow/phy/src'/file,json.loads((ROOT/'fixtures/advanced/phy.json').read_text())['files'][file]['sha256'],'_fwd_rollout_loop',torch)
    g=method(Path(os.environ['RLINF_ROOT'])/'rlinf/workers/rollout/phyai/phyai_rollout_worker.py',
        '4279be8c4b184c36cffc1d06557556cf3652475fb2129d60fe007d7fe19a3253','_reduce_rollout_outputs',torch)
    obj=SimpleNamespace(_num_steps=2,_timesteps=torch.tensor([1.,.5,0.],device=d),
        _one_step=lambda x,k:(torch.full_like(x,1.2),x),_compute_suffix_value=lambda x:x[:,0,0])
    inp=torch.ones(2,2,3,device=d)
    sigma=torch.tensor([[.5,0.],[0.,.5]],device=d)
    y,states,probs,values=f(obj,noise=inp,step_noise=torch.zeros(2,2,2,3,device=d),sigmas=sigma)
    record=SimpleNamespace(chains=states,transition_logprobs=probs,raw_values=values)
    plan=SimpleNamespace(action_chunk=1,action_dim=2,denoise_inds=torch.tensor([[0,0],[1,1]],device=d),
        request=SimpleNamespace(compute_values=False))
    selected,v=g(plan,record)
    assert v is None
    return dict(path=states[:,:,0,0].cpu().tolist(),shape=list(states.shape),transition=probs[:,:,0,0].cpu().tolist(),
                reduced=selected.cpu().tolist(),result_shape=list(selected.shape))

if __name__=='__main__':
    saved='--records' in sys.argv
    r=json.loads(OUT.read_text()) if saved else {d:run(d) for d in (['cpu','npu:0'] if '--npu' in sys.argv else ['cpu'])}
    for k,v in r.items():
        assert v['shape']==[2,3,2,3] and v['result_shape']==[2,1,2]
        for a,b in zip(v['path'][0],[1.,.3375,-.2625],strict=True):assert abs(a-b)<1e-6
        for i in [0,1]:
            assert v['transition'][i][1-i]==0
            assert abs(v['transition'][i][i]-.5*math.log(4/math.pi))<1e-6
            assert v['reduced'][i][0]==[v['transition'][i][i]]*2
        print(k,v)
    if not saved:OUT.write_text(json.dumps(r,indent=2)+'\n')
