"""Cross-check each exported PMU row against the task database from the same collector window."""
from pathlib import Path
import sqlite3,sys,csv,json
from decimal import Decimal
from window import sha
from address import save,load

def reconcile(folder,rec):
    file,=folder.rglob("ascend_pytorch_profiler.db")
    meta=[p for p in folder.rglob('info.json.*')if p.suffix[1:].isdigit()]
    with sqlite3.connect(file.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)as con:
        def select(s):return con.execute(s).fetchall()
        task=select("""SELECT t.globalTaskId,t.deviceId,t.streamId,t.taskId,t.startNs,t.endNs,s.value,c.blockNum
            FROM TASK t JOIN COMPUTE_TASK_INFO c ON t.globalTaskId=c.globalTaskId
            JOIN STRING_IDS s ON s.id=c.name ORDER BY t.startNs""")
        metrics=select("""SELECT p.globalTaskId,s.value,p.value,p.timestampNs FROM TASK_PMU_INFO p
            JOIN STRING_IDS s ON p.name=s.id""")
        rates=select("select deviceId,timestampNs,freq,dieId from AICORE_FREQ order by timestampNs")
    con.close()
    csvfile=file.with_name('kernel_details.csv')
    assert sha(csvfile)==rec['csv_sha']
    with csvfile.open()as f:raw=list(csv.DictReader(f))
    index={(device,stream,tid,start):(gid,end-start,name,blocks)for gid,device,stream,tid,start,end,name,blocks in task}
    assert len(index)==len(raw)==len(rec['tasks'])
    table={};stamps={}
    for i,name,value,ts in metrics:
        table.setdefault(i,{})[name]=value
        stamps.setdefault(i,set()).add(ts)
    joined=[];max_error={};missing=set()
    for r,q in zip(raw,rec['tasks'],strict=True):
        start=int(Decimal(r['Start Time(us)'])*1000)
        key=(int(r['Device_id']),int(r['Stream ID']),int(r['Task ID']),start)
        gid,duration,name,blocks=index[key]
        assert name==r['Name']==q['Name'] and int(r['Block Num'])==blocks
        assert abs(duration-float(r['Duration(us)'])*1000)<.01
        row=table[gid]
        for title,val in r.items():
            if title.startswith(('aic_','aiv_','aicore_time')):
                base=title.split('(')[0]
                col={'aicore_time':'aic_total_time','aiv_time':'aiv_total_time'}.get(base,base)
                if col not in row:
                    missing.add(title);continue
                expected=row[col]/(1000 if title.endswith('(us)')else 1)
                diff=abs(expected-float(val))
                max_error[title]=max(max_error.get(title,0),diff)
        joined.append([gid,duration])
    assert not missing and max(max_error.values())<=0.000501
    ordered=sorted({i for i,v in joined})
    assert len(ordered)==len(joined)
    info=load(meta[0])['DeviceInfo'][0]if meta else {}
    sample=[dict(id=i,duration_ns=duration,fields=table[i])for i,duration in joined[:5]]
    return dict(db_sha=sha(file),count=len(joined),rows=joined,examples=sample,pmu_count=len(metrics),
          frequency_samples=len(rates),freq_values=sorted({f for d,ts,f,die in rates}),
          metadata={k:info.get(k)for k in ('aic_frequency','aiv_frequency','ai_core_num','aiv_num')},
          max_delta=max_error,unmatched=sorted(missing))
def audit(folder,out):
    z=load(folder/'result.json')
    result={}
    for k,v in z['groups'].items():
        r=result[k]=reconcile(folder/k,v)
        print(k,r['count'],r['unmatched'],max(r['max_delta'].items(),key=lambda a:a[1]),r['freq_values'][:5])
    save(out,result)
if __name__=='__main__':audit(Path(sys.argv[1]),sys.argv[2])
