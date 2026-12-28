"""Fetch only two content-pinned, public WeatherNext graph constructors into a reader directory."""
from pathlib import Path
import sys,hashlib,urllib.request
repo='google-deepmind/weathernext'
commit='f2f2c5117d2f864e2d5e7c2f9f220db5e1049dd3'
pins={
 'weathernext/utils/icosahedral_mesh.py':'54cf73a69a4f647fd9fda549fb8b74675b24b9e7e9d6315fe89846f09e5fa947',
 'weathernext/utils/legacy/grid_mesh_connectivity.py':'d0c43096f1412023e3846e47d553ae4124fcad2afbf2273e5af7ac11bc3136a3'}
def sha(data):return hashlib.sha256(data).hexdigest()
def verify(root):
    for rel,h in pins.items():
        if sha((root/rel).read_bytes())!=h:raise ValueError('mismatch '+rel)
def obtain(root):
    root.mkdir()
    for rel,h in pins.items():
        p=root/rel;p.parent.mkdir(exist_ok=True,parents=True)
        url=f'https://raw.githubusercontent.com/{repo}/{commit}/{rel}'
        with urllib.request.urlopen(url,timeout=90)as f:data=f.read()
        if sha(data)!=h:raise ValueError(url)
        p.write_bytes(data)
    verify(root)
if __name__=='__main__':obtain(Path(sys.argv[1]))
