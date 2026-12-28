"""Freeze public upstream source snapshots; cache blobs in this checkout, never in a user cache."""
from __future__ import annotations
from pathlib import Path
import json,hashlib,subprocess,tempfile,re,sys,concurrent.futures
ROOT=Path(__file__).resolve().parents[2]
CACHE=ROOT/'.cache/follow'
LOCK=ROOT/'fixtures/advanced'
REPO=dict(warp120='NVIDIA/warp',mjw410='google-deepmind/mujoco_warp',nwt190='newton-physics/newton',gs='nerfstudio-project/gsplat',oft='moojink/transformers-openvla-oft',phy='mingti-org/phyai',apx='infinigence/ApxInf',vllm='vllm-project/vllm',
          omni='vllm-project/vllm-omni',sg='sgl-project/sglang',vla='huggingface/lerobot',
          ascent='vllm-project/vllm-ascend',cos='NVIDIA/cosmos',diff='huggingface/diffusers',
          mj='google-deepmind/mujoco',warp='NVIDIA/warp',mjw='google-deepmind/mujoco_warp',
          newton='newton-physics/newton',rt='RoboTwin-Platform/RoboTwin',lib='Zxy-MLlab/LIBERO-PRO',lib2='LIBERO-Pro-Team/LIBERO-Pro2.0',
          mim='NVlabs/mimicgen',triton='Ascend/triton-ascend',examples='Ascend/samples')
BASES=dict(warp120='v1.20.1',mjw410='v4.1.0',nwt190='v1.9.0',oft='bc339d9ad707454c0c115970db43c260067c61ab',vla='v0.5.1',mj='3.5.0')
def fetch(url,path):
    if path.is_file():return path.read_bytes()
    path.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as f:
        subprocess.run(['curl','-fLsS','--retry','2','--connect-timeout','15','--max-time','90',url,'-o',f.name],check=True)
        b=Path(f.name).read_bytes()
    path.write_bytes(b)
    return b

def tree(key):
    repo=REPO[key]
    f=LOCK/(key+'.json')
    d=json.loads(f.read_text()) if f.exists() else dict(repo=repo,files={})
    ref=d.get('commit') or BASES.get(key,'HEAD')
    if not d.get('commit'):
        info=json.loads(fetch(f'https://api.github.com/repos/{repo}/commits/{ref}',CACHE/key/'info.json'))
        d.update(commit=info['sha'],committed=info['commit']['committer']['date'])
    rev=d['commit']
    raw=json.loads(fetch(f'https://api.github.com/repos/{repo}/git/trees/{rev}?recursive=1',CACHE/key/'tree.json'))
    assert not raw['truncated']
    d['tree']=raw['sha']
    idx={v['path']:v for v in raw['tree'] if v['type']=='blob'}
    f.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
    return d,idx

def pin(key,paths):
    d,idx=tree(key)
    def take(path):
        assert path in idx,path
        b=fetch(f'https://raw.githubusercontent.com/{d["repo"]}/{d["commit"]}/{path}',CACHE/key/'src'/path)
        git=hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()
        assert git==idx[path]['sha'],path
        rec=dict(git=git,sha256=hashlib.sha256(b).hexdigest(),lines=len(b.splitlines()))
        if path in d['files']:assert d['files'][path]==rec,path
        return path,rec
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        for path,r in pool.map(take,paths or list(d['files'])):d['files'][path]=r
    (LOCK/(key+'.json')).write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
    print(key,d['repo'],d['commit'],d['committed'],len(idx),len(d['files']),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='batch':
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            work={k:pool.submit(pin,k,[]) for k in sys.argv[2:]}
            for k,f in work.items():
                try:f.result()
                except Exception as e:print(k,e)
    elif sys.argv[1]=='ls':
        for path in tree(sys.argv[2])[1]:
            if re.search(sys.argv[3],path,re.I):print(path)
    else:pin(sys.argv[1],sys.argv[2:])
