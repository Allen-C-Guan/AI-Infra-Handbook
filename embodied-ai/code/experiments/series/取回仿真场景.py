"""Retrieve versioned LIBERO assets inside the workspace and verify blobs."""
from pathlib import Path
import concurrent.futures as cf
import hashlib
import subprocess
import shutil
import json
import time
import urllib.parse
root=Path(__file__).resolve().parents[2]
d=json.loads((root/'fixtures/series/libero-assets.lock.json').read_text())
out=root/'data/rlinf/libero-assets'


def verify(p,a):
    if not p.is_file() or p.stat().st_size!=a['size']:
        return False
    if a.get('lfs'):
        return hashlib.sha256(p.read_bytes()).hexdigest()==a['lfs']['sha256']
    return hashlib.sha1(f"blob {a['size']}\0".encode()+p.read_bytes()).hexdigest()==a['blobId']


def fetch(a):
    name=a['rfilename']
    path=out/name
    assert out in path.resolve().parents
    if verify(path,a):
        return True
    path.parent.mkdir(exist_ok=True,parents=True)
    temp=path.with_name(path.name+'.part')
    u="https://huggingface.co/datasets/RLinf/LIBERO-assets/resolve/"+d['sha']+'/'+urllib.parse.quote(name)
    for i in range(4):
        r=subprocess.run(['curl','-fsSL','--max-time','150','-o',str(temp),u],capture_output=True)
        if not r.returncode and verify(temp,a):
            temp.replace(path)
            return True
        time.sleep((i+1)*2)
    print('missing',name,flush=True)
    return False


if __name__=='__main__':
    with cf.ThreadPoolExecutor(max_workers=7) as p:
        done=list(p.map(fetch,d['siblings']))
    print(sum(done),len(done))
    if not all(done):
        raise RuntimeError('Some verified assets are missing. Re-run to resume.')
