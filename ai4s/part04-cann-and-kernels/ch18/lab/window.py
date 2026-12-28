"""Match exported kernel rows to synchronized host windows, never by name alone."""
from decimal import Decimal as D
from pathlib import Path
import csv,json,hashlib
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def windows(folder,scope):
    f,=folder.rglob('kernel_details.csv')
    tr=f.with_name('trace_view.json')
    rows=json.loads(tr.read_text(),parse_float=str)
    spans=sorted((D(v['ts']),D(v['ts'])+D(v['dur']),v['name'][len(scope):])
                 for v in rows if v.get('ph')=='X'and v['name'].startswith(scope))
    assert spans and all(i[1]<=j[0]for i,j in zip(spans,spans[1:]))
    t0=spans[0][0]
    with f.open()as h:tasks=list(csv.DictReader(h))
    for r in tasks:
        t=D(r['Start Time(us)']);end=t+D(r['Duration(us)'])
        tags=[(i,tag)for i,(x,y,tag)in enumerate(spans)if x<=t and end<=y+D('.02')]
        assert len(tags)==1,(r['Name'],tags)
        r['window'],r['case']=tags[0]
        r['start_us']=str(t-t0)
        del r['Start Time(us)']
    return dict(trace_sha=sha(tr),csv_sha=sha(f),spans=[[str(x-t0),str(y-t0),tag]for x,y,tag in spans],tasks=tasks)
