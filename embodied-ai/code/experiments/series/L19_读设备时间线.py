"""Extract a reproducible device interval union for the two profiled OFT calls."""
from pathlib import Path
from collections import defaultdict
from decimal import Decimal
from statistics import median
import gzip, json, sys,hashlib

BASE=Path(__file__).resolve().parents[2]
S=BASE/'results/series'
archive=S/'oft-trace.json.gz'
target=S/'L19-trace.json'


def compute(raw):
    rows=json.loads(raw)
    device=next(r['pid'] for r in rows if r['name']=='process_name' and r['args']['name']=='Ascend Hardware')
    windows=[r for r in rows if r['name']=='OFT_sample_one' and r['ph']=='X']
    assert len(windows)==2
    jobs=[]
    D=lambda x:Decimal(str(x))
    for t in rows:
        if t['pid']==device and t['ph']=='X' and t['name'].startswith('aclnn'):
            start=D(t['ts'])
            jobs.append((start,start+D(t['dur']),t['name']))
    result=[]
    for r in sorted(windows,key=lambda x:D(x['ts'])):
        a=D(r['ts'])
        b=a+D(r['dur'])
        selected=sorted((max(a,x),min(b,y),n) for x,y,n in jobs if x<b and y>a)
        types=defaultdict(list)
        cursor=start=selected[0][0]
        union=Decimal(0)
        gaps=[]
        for x,y,n in selected:
            if x>cursor:gaps.append((float(cursor-a),float(x-cursor)))
            union+=max(0,y-max(cursor,x))
            cursor=max(cursor,y)
            types[n].append(float(y-x))
        span=cursor-start
        summary=sorted([(k,len(v),round(sum(v),3)) for k,v in types.items()],key=lambda row:-row[-1])
        result.append(dict(host_us=float(b-a),count=len(selected),span_us=float(span),
            covered_us=float(union),inside_uncovered_us=float(span-union),before_us=float(start-a),
            after_us=float(b-cursor),longest_gaps_us=sorted(gaps,key=lambda x:-x[1])[:6],
            summed_us_by_name=summary))
    return result


if __name__=='__main__':
    old='--records' in sys.argv
    if old:source=gzip.decompress(archive.read_bytes())
    else:
        source=(BASE/'.cache/series/trace/oft-profile.json').read_bytes()
        archive.write_bytes(gzip.compress(source,mtime=0))
    r=dict(sha256=hashlib.sha256(source).hexdigest(),windows=compute(source))
    if not old:target.write_text(json.dumps(r,indent=2)+'\n')
    else:assert json.loads(json.dumps(r))==json.loads(target.read_text())
    for a in r['windows']:
        print({k:v for k,v in a.items() if not isinstance(v,list)},a['summed_us_by_name'][:4])
