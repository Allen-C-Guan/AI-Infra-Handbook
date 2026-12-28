"""Triage static candidates. A match is a location to review, never an instruction to replace."""
from pathlib import Path
import json,sys,ast,hashlib,platform
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/advanced/L32-scan.json'
def review(t):
    hits=[]
    for f in (x for x in ast.walk(ast.parse(t)) if isinstance(x,ast.Call)):
        name=ast.unparse(f.func)
        kw={k.arg for k in f.keywords}
        if name in ('torch.zeros','torch.ones','torch.arange','torch.full','torch.tensor','torch.randn'):
            hits.append([f.lineno,name,'explicit' if 'device' in kw else 'default'])
        if name in ('torch_npu.npu_add_rms_norm','torch_npu.npu_rms_norm'):
            hits.append([f.lineno,name,'fused'])
    return sorted(hits)

def collect():
    from importlib.metadata import version,PackageNotFoundError
    packages={}
    for name in ('torch','torch-npu','torchvision','vllm','vllm-ascend','transformers','triton'):
        try:packages[name]=version(name)
        except PackageNotFoundError:packages[name]=None
    sources={}
    for key,file in [('vla','src/lerobot/policies/smolvla/modeling_smolvla.py'),
                     ('ascent','vllm_ascend/ops/layernorm.py')]:
        meta=json.loads((ROOT/f'fixtures/advanced/{key}.json').read_text())
        b=(ROOT/'.cache/follow'/key/'src'/file).read_bytes()
        assert hashlib.sha256(b).hexdigest()==meta['files'][file]['sha256']
        sources[key]=dict(sha=meta['commit'],file=file,rows=review(b))
    return dict(packages=packages,python=platform.python_version(),host=platform.machine(),sources=sources)

if __name__=='__main__':
    saved='--records' in sys.argv
    data=json.loads(OUT.read_text()) if saved else collect()
    print(data['packages'])
    assert review('x=torch.zeros(8)\ny=torch.tensor(raw,device=x.device)')==[[1,'torch.zeros','default'],[2,'torch.tensor','explicit']]
    for k,rec in data['sources'].items():
        idx=json.loads((ROOT/f'fixtures/advanced/{k}.json').read_text())
        assert rec['sha']==idx['commit'] and max(row[0] for row in rec['rows'])<=idx['files'][rec['file']]['lines']
        print(k,{kind:sum(row[-1]==kind for row in rec['rows']) for kind in ('default','explicit','fused')})
    assert [759,'torch.tensor','explicit'] in data['sources']['vla']['rows']
    if not saved:OUT.write_text(json.dumps(data,indent=2)+'\n')
