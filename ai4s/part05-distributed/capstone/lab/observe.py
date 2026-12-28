"""Retain local device windows, not wall-clock rankings from a profiling run."""
from window import *
import csv,random,json
from decimal import Decimal as D
def extract(p,order):
    f,=(p/'profile').rglob('trace_view.json')
    c=f.with_name('kernel_details.csv')
    data=sorted((q for q in json.loads(f.read_text(),parse_float=str) if q.get('ph')=='X'),key=lambda z:D(z['ts']))
    with c.open()as file:tasks=sorted(csv.DictReader(file),key=lambda z:D(z['Start Time(us)']))
    windows=[z for z in data if z['name'].startswith('vol05/')]
    assert [w['name'][6:]for w in windows]==order
    result=[]
    for w in windows:
        a=D(w['ts']);b=a+D(w['dur'])
        ev=[];calls=[]
        for z in data:
            tick=D(z['ts'])
            if not a<=tick<b or tick+D(z['dur'])>b+D('.05'):continue
            name=z['name']
            if name.startswith(('course05/','c10d::','hcom_','Hccl','aten::fft','aten::_fft','EVENT RECORD','EVENT WAIT')):
                args={k:v for k,v in z.get('args',{}).items()if k in ('alg_type','count','rank_size','data_type','Input Dims','Physic Stream Id','Task Id')}
                ev.append([name,str(tick-a),str(z['dur']),args])
        for q in tasks:
            tick=D(q['Start Time(us)'])
            if a<=tick<b and tick+D(q['Duration(us)'])<=b+D('.05'):
                calls.append([q['Type'],str(tick-a),q['Duration(us)'],q['Input Shapes'].strip('"'),q['Stream ID']])
        result.append(dict(job=w['name'][6:],us=w['dur'],events=ev,tasks=calls))
    return dict(windows=result,trace=sha(f.read_bytes()),table=sha(c.read_bytes()))

def run(i,n,dev,path,seed,sync):
    assert dev!='cpu'
    import torch_npu
    q=torch_npu.profiler
    jobs={}
    for tag,p in schedule().items():
        bag,truth=programs(i,p,dev,seed,True)
        for key,fn in bag.items():jobs[tag+'/'+key]=fn
    p=Case(128,512,8,5,2,cross=True)
    layer=Layer(p,field(p,seed),i,dev)
    for name in ['return_gemm','each_gemm','stay_gemm','partial','channel_gemm']:
        jobs['two/'+name]=lambda k=name:layer.run(k,trace=True)
    opts=q._ExperimentalConfig(profiler_level=q.ProfilerLevel.Level1)
    rng=random.Random(seed)
    labels=list(jobs);order=[]
    with q.profile(activities=[q.ProfilerActivity.CPU,q.ProfilerActivity.NPU],record_shapes=True,
          schedule=q.schedule(wait=0,warmup=1,active=3,repeat=1),
          experimental_config=opts,on_trace_ready=q.tensorboard_trace_handler(str(path/'profile')))as cap:
        for epoch in range(4):
            rng.shuffle(labels)
            for tag in labels:
                sync();dist.barrier();sync()
                with t.profiler.record_function(('vol05/' if epoch else 'warm05/')+tag):
                    y=jobs[tag]();sync()
                if epoch:order.append(tag)
                del y
            cap.step()
    return extract(path,order)
if __name__=='__main__':trial(run)
