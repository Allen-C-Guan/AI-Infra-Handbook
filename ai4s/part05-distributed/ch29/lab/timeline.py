"""Collect separately. Do not infer transfer overlap from a host wait or an HCCL envelope."""
from decimal import Decimal as D
from advance import *
import csv

def overlap(intervals,work):
    def merge(rows):
        out=[]
        for start,end in sorted(rows):
            if out and out[-1][1]>=start:out[-1]=(out[-1][0],max(out[-1][1],end))
            else:out.append((start,end))
        return out
    return sum((max(min(b,y)-max(a,x),D(0))for a,b in merge(intervals) for x,y in merge(work)),D(0))

def metrics(win):
    arith=[a for a in win['tasks'] if a[0] in ('Add','Axpy','Mul')]
    def times(z):return D(z[1]),D(z[1])+D(z[2])
    comm=[a for a in win['events'] if a[0].startswith('hcom_batchSendRecv')]
    wire=[a for a in win['events'] if a[0]=='Ub_Write_Or_Read' and a[3]['src rank']!=a[3]['dst rank']]
    assert len(comm)==(1 if win['job']=='wide' else 2)
    assert len(arith)==(6 if win['job']=='wide' else 12)
    if win['job']=='wide':return None
    out=[]
    for j in range(2):
        a,b=times(comm[j])
        m=[v for v in wire if a<=times(v)[0] and times(v)[1]<=b]
        core=[times(v) for v in arith[6*j:6*j+3]]
        assert [v[0]for v in arith[6*j:6*j+6]]==['Add','Axpy','Mul']*2
        payload=sum(int(v[3]['size(Byte)'])for v in m)
        hit=overlap(list(map(times,m)),core) if payload==4*win['cols'] else None
        out.append(dict(envelope=str(overlap([(a,b)],core)),identified=None if hit is None else str(hit),
                        seen=payload,core_us=str(sum(y-x for x,y in core))))
    return out

def collect(path,order):
    raw=[x for x in json.loads(path.read_text(),parse_float=str)if x.get('ph')=='X']
    raw.sort(key=lambda x:D(x['ts']))
    ker=path.with_name('kernel_details.csv')
    with ker.open()as f:tasks=sorted(csv.DictReader(f),key=lambda x:D(x['Start Time(us)']))
    spans=[z for z in raw if z['name'].startswith('capture/')]
    assert [z['name'][8:]for z in spans]==order
    result=[]
    for outer in spans:
        _,h,c,k=outer['name'].split('/')
        start=D(outer['ts'])
        end=start+D(outer['dur'])
        events=[]
        for z in raw:
            a=D(z['ts'])
            if not start<=a<end or a+D(z['dur'])>end+D('.02'):continue
            name=z['name']
            if name.startswith(('segment/','hcom_batchSendRecv')) or name in (
                'EVENT WAIT','EVENT RECORD','Ub_Write_Or_Read','Notify_Wait','Memcpy',
                'HcclBatchSendRecv','npu_custom_dist::wrap_batch_isend_irecv_inner'):
                cols=('Input Dims','data_type','rank_size','count','stream id','src rank','dst rank',
                      'size(Byte)','Physic Stream Id','Task Id','task id','transport type')
                args={q:v for q,v in z.get('args',{}).items() if q in cols}
                events.append([name,str(a-start),str(z['dur']),args])
        ops=[]
        for task in tasks:
            a=D(task['Start Time(us)'])
            if start<=a<end and a+D(task['Duration(us)'])<=end+D('.02'):
                ops.append([task['Type'],str(a-start),task['Duration(us)'],task['Input Shapes'].strip('"'),
                    task['Stream ID'],task['Task ID']])
        window=dict(job=k,height=int(h),cols=int(c),duration=outer['dur'],events=events,tasks=ops)
        window['intersection']=metrics(window)
        result.append(window)
    return dict(windows=result,trace=sha(path.read_bytes()),csv=sha(ker.read_bytes()))

def run(i,n,dev,p,seed,sync):
    assert dev!='cpu'
    import torch_npu
    q=torch_npu.profiler
    conf=q._ExperimentalConfig(profiler_level=q.ProfilerLevel.Level1)
    inputs={size:data(*size,seed)[0].chunk(2)[i].to(dev)for size in [(5,16384),(32,131072)]}
    jobs=[(h,c,k)for h,c in inputs for k in ('early','late','wide')]
    for h,c,k in jobs:two_frames(inputs[h,c],i,k);sync()
    order=[]
    rng=random.Random(seed)
    with q.profile(activities=[q.ProfilerActivity.CPU,q.ProfilerActivity.NPU],record_shapes=True,
          experimental_config=conf,on_trace_ready=q.tensorboard_trace_handler(str(p/'profile'))):
        for _ in range(3):
            rng.shuffle(jobs)
            for h,c,k in jobs:
                sync();dist.barrier();sync()
                tag=f'{h}/{c}/{k}'
                with t.profiler.record_function('capture/'+tag):
                    y=two_frames(inputs[h,c],i,k,trace=True);sync()
                del y
                order.append(tag)
    path,=(p/'profile').rglob('trace_view.json')
    return collect(path,order)
if __name__=='__main__':trial(run)
