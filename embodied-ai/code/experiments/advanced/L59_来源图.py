"""Recheck two data exports, derive split leakage evidence from the compact trajectory ledger."""
import json,sys,hashlib,math,random,collections
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments'))
A=ROOT/'results/advanced'
P=A/'L59.json'
def digest(v):
    if not isinstance(v,bytes):v=json.dumps(v,sort_keys=True,separators=(',',':')).encode()
    return hashlib.sha256(v).hexdigest()
def read():
    from series import records
    import pyarrow.parquet as pq
    data,images=records()
    tasks={r['task_index']:r['__index_level_0__'] for r in pq.read_table(ROOT/'data/lerobot/meta/tasks.parquet').to_pylist()}
    src=[]
    for e in range(1283,1299):
        rows=[r for r in data if r['episode_index']==e]
        t=rows[0]['task_index']
        assert all(r['task_index']==t and r['frame_index']==j for j,r in enumerate(rows))
        r0=rows[0]
        ids=[j for j,r in enumerate(data) if r['episode_index']==e]
        cams=[digest([digest(stream[i]) for i in ids]) for stream in images]
        src.append(dict(e=e,task=t,instruction=tasks[t],start=r0['index'],length=len(rows),video=r0['pts_index'],
                        metadata=digest(rows),images=cams))
    return src
def summary(src):
    # One shared temporal interval, two views of the interval as derivative examples.
    windows=[(r['e'],r['task'],t,v) for r in src for t in range(0,r['length']-7,4) for v in (0,1)]
    n=len(windows)
    perm=list(range(n))
    random.Random(3159).shuffle(perm)
    test=set(perm[:n//4])
    groups=dict(row=test,episode={i for i,r in enumerate(windows) if r[0]>=1295},
                task={i for i,r in enumerate(windows) if r[1] in (31,37)})
    reports={}
    for label,held in groups.items():
        left=[r for i,r in enumerate(windows) if i not in held]
        right=[r for i,r in enumerate(windows) if i in held]
        def share(j):return sorted(set(a[j] for a in left)&set(b[j] for b in right))
        same={(e,t) for e,f,t,v in left}
        pixels={(e,s) for e,f,t,v in left for s in range(t,t+8)}
        reports[label]=dict(train=len(left),test=len(right),common=share(0),families=share(1),
            sibling=sum((e,t) in same for e,f,t,v in right),
            overlap=sum(any((e,s) in pixels for s in range(t,t+8)) for e,f,t,v in right))
    # All windows remain visible until the provenance deletion test.
    deleted=1283
    affected=[r for r in windows if r[0]==deleted]
    records=[json.loads(l) for l in (A/'L58-episodes.jsonl').read_text().splitlines()]
    for r in records:assert digest((ROOT/r['source']).read_bytes())==r['input_sha256']
    counts={}
    for prefix in ('arm','balance','nav'):
        rows=[r for r in records if r['id'].startswith(prefix)]
        counts[prefix]=dict(attempts=len(rows),files=len({r['input_sha256'] for r in rows}),
            starts=len({r['condition']['angle'] if prefix=='balance' else digest(r['condition']) for r in rows}))
    return dict(steps=sum(r['length'] for r in src),windows=n,window_hash=digest(windows),splits=reports,dependents=len(affected),e09=counts)
def check(d):
    assert d['revisions']==json.loads((ROOT/'experiments/data.lock.json').read_text())['revisions']
    s=summary(d['episodes'])
    assert s==d['summary'] and s['steps']==2053
    assert s['splits']['row']['overlap']>0 and not s['splits']['task']['families']
    for i,r in enumerate(d['episodes'][1:]):
        a=d['episodes'][i]
        assert r['video']==a['video']+a['length'] and r['start']==a['start']+a['length']
    print(s)
    print(collections.Counter(r['task'] for r in d['episodes']))
if __name__=='__main__':
    if '--records' in sys.argv:check(json.loads(P.read_text()))
    else:
        rows=read()
        d=dict(revisions=json.loads((ROOT/'experiments/data.lock.json').read_text())['revisions'],episodes=rows,summary=summary(rows))
        check(d)
        P.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n')
