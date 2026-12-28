"""Read one local clock at a time. Distinguish the parent operation from its children."""
import csv
from decimal import Decimal as D
from window import *
import moves

def length(spans):
    merged=[]
    for a,b in sorted(spans):
        if b<=a:continue
        if merged and a<=merged[-1][1]:merged[-1]=(merged[-1][0],max(merged[-1][1],b))
        else:merged.append((a,b))
    return sum((b-a for a,b in merged),D(0))
def common(m,n):
    return length([(max(a,x),min(b,y))for a,b in m for x,y in n])
def interval(z):
    return D(z[1]),D(z[1])+D(z[2])
def metrics(w):
    tasks=w['tasks'];kind,job=w['name'].split('/')
    if kind=='move':return None
    spans=[interval(a)for a in w['events']if a[0].lower().startswith('hcom_allreduce')]
    # Exclude the terminal add that reads the collective result.
    compute=[a for a in tasks if a[0] in ('Add','Mul','Abs','MatMulV3')]
    if kind=='cube':
        branch=[interval(a)for a in compute if a[0]=='MatMulV3']
    else:
        ids=[j for j,v in enumerate(compute)if v[0]=='Abs']
        branch=[interval(z)for i in ids for z in compute[i:i+3]]
    return dict(comm=str(length(spans)),compute=str(length(branch)),overlap=str(common(spans,branch)),
                collectives=len(spans),tasks=len(branch))
def extract(path,order):
    c=path.with_name('kernel_details.csv')
    raw=[v for v in json.loads(path.read_text(),parse_float=str)if v.get('ph')=='X']
    raw.sort(key=lambda v:D(v['ts']))
    with c.open()as f:tasks=sorted(csv.DictReader(f),key=lambda z:D(z['Start Time(us)']))
    windows=[v for v in raw if v['name'].startswith('pilot31/')]
    assert [w['name'][8:]for w in windows]==order
    records=[]
    for z in windows:
        a=D(z['ts']);b=a+D(z['dur'])
        events=[];calls=[]
        for e in raw:
            now=D(e['ts'])
            if not a<=now<b or now+D(e['dur'])>b+D('.05'):continue
            name=e['name']
            if name.startswith(('section31/','c10d::','hcom_','Hccl')) or name in ('EVENT RECORD','EVENT WAIT'):
                keys=('count','rank_size','alg_type','data_type','Physic Stream Id','Task Id','Input Dims')
                meta={k:v for k,v in e.get('args',{}).items()if k in keys}
                events.append([name,str(now-a),str(e['dur']),meta])
        for t0 in tasks:
            now=D(t0['Start Time(us)'])
            if a<=now<b and now+D(t0['Duration(us)'])<=b+D('.05'):
                calls.append([t0['Type'],str(now-a),t0['Duration(us)'],t0['Input Shapes'].strip('"'),t0['Stream ID']])
        item=dict(name=z['name'][8:],elapsed=str(z['dur']),events=events,tasks=calls)
        item['sums']=metrics(item)
        records.append(item)
    return dict(windows=records,trace=sha(path.read_bytes()),csv=sha(c.read_bytes()))
def run(i,n,dev,p,seed,sync):
    assert dev!='cpu'
    import torch_npu
    q=torch_npu.profiler
    config=q._ExperimentalConfig(profiler_level=q.ProfilerLevel.Level1)
    jobs={}
    for j,kind in enumerate(('cube','vector')):
        a,_=sample(i,4096,1024,seed+2+j,dev,kind)
        for tag in ('comm','math','serial','parallel','cut2'):
            jobs[kind+'/'+tag]=lambda x=a,k=kind,t0=tag:launch(x,k,t0,True)
    small=moves.programs(moves.source(i,65536,dev),i)
    for key in ('reduce','ring','block/fixed','ragged/variable','quiet/variable','ragged/padded','split_sum'):
        jobs['move/'+key.replace('/','_')]=small[key]
    labels=list(jobs)
    rng=random.Random(seed);order=[]
    with q.profile(activities=[q.ProfilerActivity.CPU,q.ProfilerActivity.NPU],record_shapes=True,
          schedule=q.schedule(wait=0,warmup=1,active=3,repeat=1),
          experimental_config=config,on_trace_ready=q.tensorboard_trace_handler(str(p/'profile')))as cap:
        for epoch in range(4):
            rng.shuffle(labels)
            for tag in labels:
                sync();dist.barrier();sync()
                with t.profiler.record_function(('pilot31/' if epoch else 'warm31/')+tag):
                    y=jobs[tag]();sync()
                if epoch:order.append(tag)
                del y
            cap.step()
    f,=(p/'profile').rglob('trace_view.json')
    return extract(f,order)
if __name__=='__main__':trial(run)
