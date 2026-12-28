"""Fetch the public revision used for the OpenVLA-OFT component lab."""
from pathlib import Path
import concurrent.futures as cf
import hashlib
import json
import subprocess
import os
import time
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/rlinf/oft'
MANIFEST=ROOT/'fixtures/series/oft.lock.json'
BLOCK=32*1024*1024


def fetch_chunk(args):
    name,url,l,r=args
    dest=OUT/(name+f'.part-{l}')
    if dest.exists() and dest.stat().st_size==r-l:
        return dest
    for n in range(4):
        params=['curl','-fsSL','--connect-timeout','20','--max-time','240',
                '--max-filesize',str(max(r-l,1048576)),'-o',str(dest)+'.tmp']
        if r-l==BLOCK or l:
            params+=['--range',f'{l}-{r-1}']
        code=subprocess.run(params+[url]).returncode
        tmp=Path(str(dest)+'.tmp')
        if not code and tmp.stat().st_size==r-l:
            tmp.replace(dest)
            return dest
        time.sleep(1+n*2)
    raise ValueError((name,l,r))


def main():
    import sys
    manifest=json.loads(MANIFEST.read_text())
    OUT.mkdir(parents=True,exist_ok=True)
    for row in sorted(manifest['files'],key=lambda r:r['size']):
        name=row['rfilename']
        if '--small' in sys.argv and row['size']>BLOCK:
            continue
        out=OUT/name
        n=row['size']
        url=f"https://huggingface.co/{manifest['repo']}/resolve/{manifest['commit']}/{name}"
        parts=[]
        if not (out.exists() and out.stat().st_size==n):
            jobs=[(name,url,i,min(i+BLOCK,n)) for i in range(0,n,BLOCK)]
            with cf.ThreadPoolExecutor(max_workers=5) as pool:
                parts=list(pool.map(fetch_chunk,jobs))
            with (OUT/(name+'.tmp')).open('wb') as buf:
                for p in parts:
                    buf.write(p.read_bytes())
            (OUT/(name+'.tmp')).replace(out)
        if 'lfs' in row:
            h=hashlib.sha256()
            expected=row['lfs']['sha256']
        else:
            h=hashlib.sha1(f'blob {n}\0'.encode())
            expected=row['blobId']
        with out.open('rb') as f:
            for b in iter(lambda:f.read(1024*1024),b''):
                h.update(b)
        if h.hexdigest()!=expected:
            out.replace(OUT/(name+'.bad'))
            raise ValueError(name)
        for p in parts:
            p.unlink()
        print(name,n,h.hexdigest(),flush=True)


if __name__=='__main__':
    main()
