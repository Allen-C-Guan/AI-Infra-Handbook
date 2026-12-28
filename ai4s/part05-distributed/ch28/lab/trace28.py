"""Match actual host and device tasks inside isolated, synchronized windows."""
from decimal import Decimal as D
from exchange import *
from project import program
import csv

def run(i,n,dev,p,seed,sync):
    assert dev!='cpu'
    import torch_npu
    q=torch_npu.profiler
    conf=q._ExperimentalConfig(profiler_level=q.ProfilerLevel.Level1)
    graph=ring(8192)
    x,h=features(8192,32)
    gold=cpu_reference(graph,x,h)
    jobs={}
    for rule in ('node','edges','scatter'):
        for mode in ('once','edge'):
            op=Operator(graph,build(graph,choose(graph,rule),mode),i,dev)
            a,dy=input_for(op,x,h)
            for grad in [False,True]:
                f=make_task(op,a,dy,grad)
                verify_all(f,oracle_for(op,gold,grad))
                jobs[rule+'/'+mode+('/train'if grad else '/front')]=f
            if rule=='scatter' and mode=='once':
                w=((t.arange(32*128).reshape(32,128)*3+t.arange(32).view(-1,1)*2)%13-6).float()/8
                for tag in ('edge','early','late'):jobs['projection/'+tag]=program(op,a,w.to(dev),tag)
    for f in jobs.values():f();sync()
    names=list(jobs);rng=random.Random(seed);order=[]
    with q.profile(activities=[q.ProfilerActivity.CPU,q.ProfilerActivity.NPU],record_shapes=True,
           experimental_config=conf,on_trace_ready=q.tensorboard_trace_handler(str(p/'profile'))):
        for _ in range(2):
            rng.shuffle(names)
            for k in names:
                sync();dist.barrier();sync()
                with t.profiler.record_function('cut28/'+k):
                    output=jobs[k]();sync()
                order.append(k)
                del output
    path,=(p/'profile').rglob('trace_view.json')
    raw=[z for z in json.loads(path.read_text(),parse_float=str)if z.get('ph')=='X']
    ranges=sorted((D(z['ts']),D(z['ts'])+D(z['dur']),z['name'][6:])for z in raw if z['name'].startswith('cut28/'))
    assert order==[k for a,b,k in ranges]
    start=ranges[0][0]
    ker=path.with_name('kernel_details.csv')
    with ker.open() as f:tasks=list(csv.DictReader(f))
    windows=[]
    for a,b,k in ranges:
        pieces=[];cells=[]
        for z in raw:
            ts=D(z['ts']);name=z['name']
            if not a<=ts<b or ts+D(z['dur'])>b+D('.02'):continue
            if name.startswith('hcom_alltoall')or name in ('HcclAlltoAllV','c10d::alltoall_base_','aclnnMatmul','aclnnIndexAdd'):
                args={x:y for x,y in z.get('args',{}).items()if x in ('rank_size','alg_type','count','data_type')}
                pieces.append([name,str(ts-start),str(z['dur']),args])
        for z in tasks:
            ts=D(z['Start Time(us)'])
            if a<=ts<b and ts+D(z['Duration(us)'])<=b+D('.02'):
                cells.append([z['Type'],str(ts-start),z['Duration(us)'],z['Input Shapes']])
        windows.append(dict(case=k,begin=str(a-start),end=str(b-start),events=pieces,tasks=cells))
    return dict(windows=windows,trace=sha(path.read_bytes()),csv=sha(ker.read_bytes()))
if __name__=='__main__':trial(run)
