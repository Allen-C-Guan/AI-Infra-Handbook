"""Keep the matched start and end timestamps from the serial GE graph builder log."""
from pathlib import Path
import re,datetime,json,sys
def read(file):
    runs=[];started={}
    for line in file.read_text(errors='replace').splitlines():
        m=re.search(r'GE\((\d+),[^)]+\):(\d{4}-\d\d-\d\d-\d\d:\d\d:\d\d\.\d{3}\.\d{3}) \[graph_manager\.cc:\d+\](\d+) PreRun:(.+)',line)
        if not m:continue
        pid,t,tid,msg=m.groups();key=(pid,tid)
        dt=datetime.datetime.strptime(t[:-4]+t[-3:],'%Y-%m-%d-%H:%M:%S.%f')
        if msg.startswith('PreRun start:'):
            if key in started:raise ValueError('overlapping callbacks')
            started[key]=(t,dt,msg.split('graph name ')[-1].rstrip('.'))
        if 'GE PreRun End'in msg and key in started:
            start,first,name=started.pop(key)
            runs.append(dict(name=name,begin=start,end=t,span_us=round((dt-first).total_seconds()*1e6)))
    return runs
if __name__=='__main__':
    a=read(Path(sys.argv[1]))
    with Path(sys.argv[2]).open('x')as f:json.dump(a,f,indent=1)
    print([v['span_us']for v in a])
