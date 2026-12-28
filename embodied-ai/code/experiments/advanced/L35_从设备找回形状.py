"""Read one Chrome trace. Convert absolute timestamps before subtracting. A device event is counted once."""
from pathlib import Path
import json,gzip,hashlib,sys,math
from decimal import Decimal
from collections import Counter,defaultdict
from statistics import median
ROOT=Path(__file__).resolve().parents[2]
S=ROOT/'results/advanced'
OUT=S/'L35.json'

def ps(x):return int(Decimal(str(x))*1000000)
def start(e):return ps(e['ts'])
def lane(e):return (e['pid'],e['tid'])
def at(e):return (*lane(e),start(e))
def end(e):return start(e)+ps(e['dur'])
def fields(e,key):
    return [a.strip().replace('c10::','') for a in e['args'].get(key,'').split(';')]

def window(events):
    if not events:return dict(n=0,union_us=0,sum_us=0)
    prev=0
    total=0
    for e in sorted(events,key=start):
        total+=max(0,end(e)-max(prev,start(e)))
        prev=max(prev,end(e))
    return dict(n=len(events),union_us=total/1000000,sum_us=sum(ps(e['dur']) for e in events)/1000000)

def flow(events,cat):
    ids={e['id']:e for e in events if e.get('cat')==cat and e['ph']=='s'}
    pairs={at(e):ids[e['id']] for e in events if e.get('cat')==cat and e['ph']=='f'}
    assert len(ids)==len(pairs)
    return pairs

def analyze():
    raw=gzip.decompress((S/'L35-chrome.json.gz').read_bytes())
    assert hashlib.sha256(raw).hexdigest()==json.loads((S/'L35-input.json').read_text())['sha256']
    events=json.loads(raw)
    hardware=next(e['pid'] for e in events if e['name']=='process_name' and e['args']['name']=='Ascend Hardware')
    tasks=[e for e in events if e['pid']==hardware and e['ph']=='X' and 'Task Type' in e['args']]
    assert len(set(at(e) for e in tasks))==len(tasks)
    torchflow=flow(events,'async_npu')
    hostflow=flow(events,'HostToDevice')
    qflow=flow(events,'async_task_queue')
    launch={e['args']['connection_id']:e for e in events if e['name']=='Node@launch'}
    req,=[e for e in events if e['name']=='BOWL/request-0']
    cpu=sorted([e for e in events if e.get('cat')=='cpu_op' and e['ph']=='X' and lane(e)==lane(req)],key=start)
    groups=defaultdict(list)
    phases=defaultdict(list)
    names=defaultdict(list)
    calls=defaultdict(list)
    sample={}
    attention=defaultdict(list)
    counts=Counter()
    qbyid={r['args']['correlation_id']:r for r in events if r.get('cat')=='dequeue'}
    # Sweep in host time, keeping half-open CPU ranges enclosing the source endpoint.
    ix=0
    alive=[]
    for task in sorted(tasks,key=lambda e:start(torchflow[at(e)])):
        source=torchflow[at(task)]
        actual=hostflow[at(task)]
        cid=task['args']['connection_id']
        if cid in launch and at(launch[cid])==at(actual):counts['also_node']+=1
        if start(task)<start(source):counts['device_before_host_marker']+=1
        x=start(source)
        assert lane(source)==lane(req)
        while ix<len(cpu) and start(cpu[ix])<=x:
            alive.append(cpu[ix])
            ix+=1
        alive=[a for a in alive if end(a)>x]
        frames=sorted(alive,key=lambda e:ps(e['dur']))
        scopes=[e['name'][5:] for e in frames if e['name'].startswith('BOWL/')]
        assert 'request-0' in scopes
        phase=scopes[0]
        phases[phase].append(task)
        names[task['name']].append(task)
        flow_id=at(source)
        calls[flow_id].append(task)
        for f in frames:
            if f['name']=='aten::scaled_dot_product_attention':
                attention[phase+' '+fields(f,'Input Dims')[0]].append(task)
        if task['name'].startswith(('aclnnMatmul_MatMulV3Common','aclnnAddmm_MatMulV3Common')):
            group='linear'
            api='aten::linear'
        elif task['name']=='aclnnInplaceCopy_CastAiCore_Cast':
            group='cast'
            api='aten::copy_'
        else:continue
        ancestors=[f for f in frames if f['name']==api]
        if len(ancestors)!=1:
            counts['ambiguous_'+group]+=1
            continue
        anc=ancestors[0]
        shapes=fields(anc,'Input Dims')
        types=fields(anc,'Input type')
        if group=='linear':shape=shapes[0]+' @ '+shapes[1]
        else:shape=shapes[1]+' '+types[1]+' -> '+types[0]
        groups[(group,phase,shape)].append(task)
        if phase not in sample and group=='linear':
            sample[phase]=dict(op=task['name'],module=phase,shape=shape,connection=cid,
                async_npu=source['id'],host_ns=(x-start(req))//1000,device_ns=(start(task)-start(req))//1000,duration_us=task['dur'],
                parents=[a['name'] for a in frames[:6]])
    demo=sample['backbone']
    node=launch[demo['connection']]
    def encloses(a,b):
        return start(a)<=start(b) and end(a)>=end(b) and a['tid']==b['tid']
    deq,=[e for e in qbyid.values() if encloses(e,node)]
    eq,=[e for e in events if e.get('cat')=='enqueue' and e['args']==deq['args']]
    demo['queue']=dict(correlation=eq['args']['correlation_id'],enqueue=eq['ts'],dequeue=deq['ts'],node=node['ts'])
    summary=[dict(group=k,phase=p,shape=s,**window(items)) for (k,p,s),items in groups.items()]
    summary.sort(key=lambda d:(d['group'],-d['sum_us']))
    kernels=[e for e in tasks if e['name'].startswith('aclnn')]
    return dict(n=len(events),request_us=req['dur'],device=window(tasks),selected=window(kernels),
        phases={p:window(x) for p,x in phases.items()},raw=counts,shapes=summary,examples=sample,
        attention={k:dict(**window(v),cast=window([e for e in v if e['name']=='aclnnInplaceCopy_CastAiCore_Cast']),operations=dict(Counter(e['name'] for e in v))) for k,v in attention.items()},
        n_source=len(calls),multiplicity=dict(Counter(map(len,calls.values()))),
        queue_pairs=len(qflow),dequeue=len(qbyid),
        names={k:window(v) for k,v in sorted(names.items(),key=lambda v:-len(v[1]))})

def verify(d):
    assert sum(a['n'] for a in d['phases'].values())==d['device']['n']
    for k in ('linear','cast'):
        n=sum(v['n'] for v in d['shapes'] if v['group']==k)
        print(k,n)
        for row in [a for a in d['shapes'] if a['group']==k][:7]:print(row)
    print({k:v for k,v in d.items() if k not in ('names','examples','shapes','attention')})

if __name__=='__main__':
    r=json.loads(json.dumps(analyze()))
    verify(r)
    if '--records' in sys.argv:assert json.loads(OUT.read_text())==r
    else:OUT.write_text(json.dumps(r,indent=2)+'\n')
