"""Fetch fixed GitHub source archives, check hashes, and audit all pinned RLinf citations."""
from pathlib import Path
import hashlib, json, re, subprocess, sys, tarfile
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parents[2]
CACHE=ROOT/'.cache/series'
LOCK=json.loads((ROOT/'fixtures/series/rlinf.lock.json').read_text())
sources=[
    ('rlinf','RLinf/RLinf',LOCK['commit'],'7eadfd472ec40e705823ec2e653d7e50e51990e8e4e4bf14ed846477460b8db0'),
    ('prismatic','moojink/openvla-oft','e4287e94541f459edc4feabc4e181f537cd569a8','a78dca225891e88ace1bd0033648ee06584371a75fe20b67e0218354cd4b9020'),
    ('oft-hf','moojink/transformers-openvla-oft','bc339d9ad707454c0c115970db43c260067c61ab','0d18ca25c36e2bc6a3dde4f2d4ee0b94f508652f84738ed9d71490acb74a39ae'),
]


def download(key,repo,rev,digest):
    dst=CACHE/(repo.split('/')[1]+'-'+rev)
    arc=CACHE/(key+'.tar.gz')
    if not arc.exists():
        temp=arc.with_suffix('.part')
        subprocess.run(['curl','-fsSL','--retry','3',f'https://codeload.github.com/{repo}/tar.gz/{rev}','-o',str(temp)],check=True)
        if hashlib.sha256(temp.read_bytes()).hexdigest()!=digest:raise ValueError(repo+' SHA256 mismatch')
        temp.replace(arc)
    if hashlib.sha256(arc.read_bytes()).hexdigest()!=digest:raise ValueError(repo+' SHA256 mismatch')
    if not dst.exists():
        with TemporaryDirectory(dir=CACHE) as f,tarfile.open(arc) as bundle:
            bundle.extractall(f,filter='data')
            (Path(f)/dst.name).rename(dst)
    print(repo,rev,flush=True)
    return dst


def verify(base):
    for row in LOCK['files']:
        path=base/row['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256'],path
    seen=set()
    for src in ROOT.parent.glob('book*/*/*.md'):
        for target in re.findall(r'https://github\.com/RLinf/RLinf/blob/'+LOCK['commit']+r'/([^)\s]+)',src.read_text()):
            if target in seen:continue
            name,_,line=target.partition('#')
            path=base/name
            assert path.is_file(),(src,target)
            if line:
                for i in re.findall(r'L(\d+)',line):assert int(i)<=len(path.read_bytes().splitlines()),target
            seen.add(target)
    print(len(LOCK['files']),'locked file hashes,',len(seen),'distinct pinned code links checked')


if __name__=='__main__':
    CACHE.mkdir(parents=True,exist_ok=True)
    verify(download(*sources[0]))
    if '--oft' in sys.argv:
        for src in sources[1:]:download(*src)
