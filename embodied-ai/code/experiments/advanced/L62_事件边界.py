"""Surface appearance and actuator gap are different observations. No object pose is inferred."""
from pathlib import Path
import sys,json,hashlib,csv,statistics
ROOT=Path(__file__).resolve().parents[2]
S=ROOT/'results/advanced'
P=S/'L62-ticks.json'
def run():
    rows=list(csv.DictReader((ROOT/'results/episode.csv').open()))
    g=[float(r['gap']) for r in rows]
    commands=[j for j in range(1,len(g)) if rows[j]['g']!=rows[j-1]['g']]
    closed=[j for j,v in enumerate(g) if v<.015]
    full=set(closed)
    assert full==set(range(min(full),max(full)+1))
    def interval(stride,shift,missing):
        seen=[i for i in range(0,len(rows),stride) if i not in missing and 0<=i+shift<len(rows)]
        begin=next(i for i in seen if g[i+shift]<.015)
        end=next(i for i in seen if i>begin and g[i+shift]>=.015)
        pred=set(range(begin,end))
        return [begin,end,len(pred&full)/len(pred|full)]
    versions=[interval(*args) for args in [(1,0,[]),(5,0,[]),(5,0,[65]),(1,2,[])]]
    d=json.loads((S/'L62.json').read_text())
    digest={}
    out=[]
    for batch in [1,4]:
        vals=[r for r in d['votes'] if r['batch']==batch]
        tally=[]
        for i in sorted(set(r['frame'] for r in vals)):
            pred=[]
            for mode in (0,1):
                v=next(r['ab'] for r in vals if r['frame']==i and r['mode']==mode)
                pred.append([(v[0]>=v[1])!=bool(mode),abs(v[0]-v[1])])
            for j in (0,1):
                p=ROOT/f'fixtures/control/{j}-{i}.png'
                digest[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
            tally.append([i,g[i]>.06,*pred])
        report=[]
        for th in (0.,.05,.10):
            keep=[row for row in tally if row[2][0]==row[3][0] and min(row[2][1],row[3][1])>=th]
            report.append([th,len(keep),sum(y==a[0] for i,y,a,b in keep)])
        out.append(dict(batch=batch,items=tally,review=report))
    # Same initial view, two very different reasons for refusing a physical grasp label.
    tests=[r for r in json.load(open(S/'L60.json'))['cases'] if r['plan']=='retrieve' and r['i'] in (12,13)]
    assert tests[0]['case'][:3]==tests[1]['case'][:3] and tests[0]['trial']['accepted']!=tests[1]['trial']['accepted']
    return dict(commands=commands,near=versions,images=digest,guards=out,contrast=[r['trial']['accepted'] for r in tests])
def check(d):
    print(d['commands'],d['near'],d['contrast'])
    for r in d['guards']:
        print(r['batch'],r['review'],[u[0] for u in r['items'] if u[2][0]==u[3][0]])
if __name__=='__main__':
    d=run()
    check(d)
    if '--records' in sys.argv:assert d==json.loads(P.read_text())
    else:P.write_text(json.dumps(d,indent=2)+'\n')
