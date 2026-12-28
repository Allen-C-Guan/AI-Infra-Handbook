"""Assemble an isolated local offline SmolVLM2 from pinned, verified upstream files."""
from pathlib import Path
import json,subprocess,hashlib,shutil
R=Path(__file__).resolve().parents[2]
record=json.loads((R/'results/smol_sources.json').read_text())[0]
out=R/'data/vision500'
out.mkdir(parents=True,exist_ok=True)
files=dict(record['files'])
files['model.safetensors']='b9bfd456c9472c0acd5719d6e514c4b859891af205ee1a736552fd3497b8b0c3'
for name,sha in files.items():
    p=out/name
    if not p.is_file():
        cached=R/'data/smolbase'/name
        if cached.is_file():shutil.copy2(cached,p)
        else:
            url=f"https://huggingface.co/{record['repo']}/resolve/{record['sha']}/{name}?download=true"
            partial=p.with_suffix('.partial')
            subprocess.run(['curl','--retry','3','-fLsS',url,'-o',str(partial)],check=True)
            with partial.open('rb') as src:assert hashlib.file_digest(src,'sha256').hexdigest()==sha
            partial.replace(p)
    with p.open('rb') as src:assert hashlib.file_digest(src,'sha256').hexdigest()==sha,p
print(out,len(files))
