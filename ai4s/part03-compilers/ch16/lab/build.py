"""Extract the declared edge list from GE's tagged textual graph copies."""
from pathlib import Path
import json,hashlib,re,subprocess,sys,os
NAMES=['direct32','direct64','zero64','zero32','slots64','slots32','broadcast64']
def extract(file):
    text=file.read_text()
    name=re.search(r'^  name: "(.*?)"',text,re.M)[1]
    entries=[]
    for row in re.finditer(r'^  op \{\n([\s\S]+?)^  \}',text,re.M):
        op=row[1]
        def field(tag):return re.findall(r'^    '+tag+r': "(.*?)"',op,re.M)
        entries.append([field('name')[0],field('type')[0],field('input')])
    if not entries:raise ValueError(file)
    return dict(name=name,file=file.name,sha=hashlib.sha256(file.read_bytes()).hexdigest(),ops=entries)
def analyze(root):
    whole=json.loads((root/'witness/result.json').read_text())['cases']
    result={}
    for pos,tag in enumerate(NAMES):
        region={}
        for stage in ['GraphPreRunBegin','PreRunAfterOptimizeGraphBeforeBuild','Build','PreRunAfterBuild']:
            p,=root.rglob(f'ge_proto_*_graph_{pos}_{stage}.txt')
            region[stage]=extract(p)
        submitted=whole[tag]['stages'][0]['submitted']
        assert [a[:2]for a in submitted]==[a[:2]for a in region['GraphPreRunBegin']['ops']]
        assert len({q['name'] for q in region.values()})==1
        result[tag]=region
        print('BUILD',tag,[len(q['ops'])for q in region.values()],flush=True)
    with (root/'result.json').open('x')as f:json.dump(result,f,indent=1)
def main(root):
    root=root.resolve()
    root.mkdir()
    env=dict(os.environ,DUMP_GRAPH_LEVEL='PreRunBegin|Build',DUMP_GE_GRAPH='2',DUMP_GRAPH_PATH=str(root))
    with (root/'trace.log').open('x')as f:
        subprocess.run([sys.executable,str(Path(__file__).resolve().with_name('ge.py')),'witness',*NAMES],
                    env=env,cwd=root,check=True,stdout=f,stderr=subprocess.STDOUT)
    analyze(root)
if __name__=='__main__':main(Path(sys.argv[1]))
