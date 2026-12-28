"""Join an actual hardware task to its host span using exact decimal microseconds."""
import csv,hashlib,sys,json
from decimal import Decimal
from pathlib import Path
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def trace(src):
    folder,=src.glob('*/ASCEND_PROFILER_OUTPUT')
    f=folder/'kernel_details.csv'
    g=folder/'trace_view.json'
    with f.open() as stream:raw=list(csv.DictReader(stream))
    traces=json.loads(g.read_text(),parse_float=str)
    intervals=[e for e in traces if e.get('name','').startswith('chapter14/') and e.get('ph')=='X']
    assert len(intervals)==2
    origin=Decimal(intervals[0]['ts'])
    data=[]
    for event in raw:
        name=event['Name'];begin=Decimal(event['Start Time(us)']);duration=Decimal(event['Duration(us)'])
        span,=[z for z in intervals if Decimal(z['ts'])<=begin and begin+duration<=Decimal(z['ts'])+Decimal(z['dur'])+Decimal('0.01')]
        v,=[t for t in traces if t.get('name')==name and t.get('ph')=='X' and Decimal(t['ts'])==begin]
        entry=dict(name=name,phase=span['name'].split('/')[-1],start_us=str(begin-origin),duration_us=str(duration),
               shapes=event['Input Shapes'],types=event['Input Data Types'],outputs=event['Output Shapes'],
               task={k:v['args'].get(k)for k in ('Task Type','Model Id','Task Id','Physic Stream Id')})
        data.append(entry)
    return dict(raw_csv=sha(f),raw_trace=sha(g),spans=[[e['name'],str(Decimal(e['ts'])-origin),str(e['dur'])]for e in intervals],kernels=data)
def main(root,out):
    report=json.loads((root/'report.json').read_text())
    z={k:dict(result=report[k],**trace(root/k))for k in report}
    with out.open('x')as f:json.dump(z,f,indent=1)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
