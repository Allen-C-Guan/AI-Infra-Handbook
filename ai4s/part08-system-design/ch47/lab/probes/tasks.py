"""Preserve event and copy activity too. kernel_details alone cannot show the hand-off."""
from pathlib import Path
import csv,json,sys,hashlib
from decimal import Decimal
from collections import Counter
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def scan(folder):
    info=json.loads((folder/'events.json').read_text())
    result={}
    for mode,data in info['records'].items():
        path,=(folder/mode).rglob('task_time.csv')
        with path.open() as f:q=sorted(csv.DictReader(f),key=lambda x:Decimal(x['task_start(us)']))
        first=Decimal(q[0]['task_start(us)'])
        a=[[x['stream_id'],x['task_id'],x['kernel_type'],str(Decimal(x['task_start(us)'])-first),x['task_time(us)']]for x in q]
        detail=Counter((row[3],row[4])for row in data['rows'])
        core=Counter((r[0],r[1])for r in a if r[2]=='AI_VECTOR_CORE')
        result[mode]=dict(source=sha(path),rows=a,same_tasks=core==detail)
    return dict(script=sha(Path(__file__)),source=sha(folder/'events.json'),modes=result)
if __name__=='__main__':
    with Path(sys.argv[2]).open('x')as f:json.dump(scan(Path(sys.argv[1])),f,separators=(',',':'))
