"""Segment kernel_details.csv by device barriers, then join hcom events in order.
The initial host-bounded extraction stays separate for a falsifiable comparison."""
from evidence import *
import csv,sys,hashlib,random
from decimal import Decimal as D
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def local(folder,r):
    f,=folder.rglob('trace_view.json')
    c=f.with_name('kernel_details.csv')
    assert digest(f)==r['trace'] and digest(c)==r['table']
    data=sorted((e for e in json.loads(f.read_text(),parse_float=str) if e.get('ph')=='X'),key=lambda e:D(e['ts']))
    labels=[e for e in data if e['name'].startswith('vol05/')]
    hcom=[e for e in data if e['name'].startswith('hcom_')]
    with c.open()as fd:
        rows=sorted(csv.DictReader(fd),key=lambda v:D(v['Start Time(us)']))
    begin=[i for i,v in enumerate(rows) if v['Type']=='OnesLike']
    assert len(labels)==len(begin)==len(r['windows'])==69 and begin[0]==0
    index=0;results=[]
    for i,(j,w,label)in enumerate(zip(begin,r['windows'],labels,strict=True)):
        assert label['name'][6:]==w['job']
        block=rows[j:begin[i+1] if i+1<len(begin)else None]
        assert block[1]['Type'].startswith('hcom_allReduce_') and block[2]['Type']=='HcclLaunchAicpuKernel'
        a=D(block[1]['Start Time(us)'])+D(block[1]['Duration(us)'])
        zero=D(label['ts']);stop=zero+D(label['dur'])
        events=[];tasks=[]
        for k,v in enumerate(block):
            tag=v['Type']
            start=D(v['Start Time(us)']);duration=D(v['Duration(us)'])
            if tag.startswith('hcom_'):
                e=hcom[index];index+=1
                assert e['name'].startswith(tag) and abs(D(e['ts'])-start)<D('.01') and abs(D(e['dur'])-duration)<D('.01')
                args={key:val for key,val in e['args'].items() if key in ('alg_type','count','rank_size','data_type')}
                if k==1:
                    assert args['count']==1
                    continue
                assert args['count']>1
                events.append([e['name'],str(start-a),str(duration),args])
            if k<3:continue
            assert start>=a
            tasks.append([tag,str(start-a),str(duration),v['Input Shapes'].strip('"'),v['Stream ID']])
        assert tasks
        if i+1<len(begin):assert max(span(v)[1] for v in tasks)+a<=D(rows[begin[i+1]]['Start Time(us)'])
        results.append(dict(job=w['job'],tasks=tasks,events=events,host_kept=len(comm(w)),
            host_kept_tasks=len(w['tasks']),device_origin_from_host=str(a-zero),host_end=str(stop-a)))
    assert index==len(hcom)
    return dict(r,windows=results)
def aligned(folder):
    raw=read(folder/'observe.json')
    rs=raw['ranks']
    assert all([w['job']for w in r['windows']]==[w['job']for w in rs[0]['windows']] for r in rs)
    return dict(raw,ranks=[local(folder/'observe-work'/f'work{i}',v)for i,v in enumerate(rs)])
if __name__=='__main__':
    from verify import audit_trace
    folder=Path(sys.argv[1]).resolve()
    a=aligned(folder)
    audit_trace(a['ranks'],True)
    if len(sys.argv)>2:
        dst=Path(sys.argv[2])
        if dst.exists():assert a==read(dst.resolve())
        else:dst.write_text(json.dumps(a,separators=(',',':'),allow_nan=False))
    for r in a['ranks']:
        print(r['rank'],len(r['windows']),sum(len(comm(w))-w['host_kept']for w in r['windows']))
