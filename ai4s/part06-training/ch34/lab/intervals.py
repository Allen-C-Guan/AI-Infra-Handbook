"""Relate FSDP calls to observed device intervals. Independent from throughput clocks."""
from groups import *
from decimal import Decimal as D
import csv

def span(row):return D(row[1]),D(row[1])+D(row[2])
def length(q):
    a=[];value=D(0)
    for l,r in sorted(q):
        if l>=r:continue
        if a and l<=a[-1][1]:a[-1]=(a[-1][0],max(a[-1][1],r))
        else:a.append((l,r))
    return sum((r-l for l,r in a),value)
def metrics(calls,tasks):
    a=list(map(span,calls))
    ops=[v for v in tasks if v[0]in ('MatMulV3','MatMul','BatchMatMulV3')]
    c=list(map(span,ops))
    common=length([(max(u,x),min(v,y))for u,v in a for x,y in c])
    return dict(matrix_count=len(ops),communication=str(length(a)),matmul=str(length(c)),common=str(common))
def extract(folder,order):
    f,=(folder/'profile').rglob('trace_view.json')
    c=f.with_name('kernel_details.csv')
    events=sorted([v for v in json.loads(f.read_text(),parse_float=str)if v.get('ph')=='X'],key=lambda v:D(v['ts']))
    with c.open() as file:
        tasks=sorted(csv.DictReader(file),key=lambda v:D(v['Start Time(us)']))
    marks=[z for z in events if z['name'].startswith('course34/')]
    assert order==[z['name'][9:]for z in marks]
    allcom=[v for v in events if v['name'].startswith('hcom_')]
    barriers=[v for v in allcom if v['name'].startswith('hcom_allReduce')and v['args'].get('count')==1]
    assert len(barriers)==len(order),(len(barriers),len(order))
    result=[]
    for j,k in enumerate(order):
        host=D(marks[j]['ts']);last=host+D(marks[j]['dur'])
        left=D(barriers[j]['ts'])+D(barriers[j]['dur'])
        right=D(barriers[j+1]['ts'])if j+1<len(order)else D('Infinity')
        calls=[[v['name'],str(D(v['ts'])-left),str(v['dur']),v['args'].get('count')]for v in allcom
            if left<=D(v['ts'])<right]
        trace=[]
        for v in tasks:
            tick=D(v['Start Time(us)'])
            if left<=tick<right and not v['Type'].startswith(('hcom_','Hccl','OnesLike')):
                trace.append([v['Type'],str(tick-left),v['Duration(us)'],v['Input Shapes'],v['Stream ID']])
        phases=[[e['name'],str(D(e['ts'])-host),str(e['dur'])]for e in events if host<=D(e['ts'])<last and
                e['name'].startswith(('FSDP::','c10d::','FullyShardedDataParallel'))]
        result.append(dict(name=k,host=phases,wire=calls,tasks=trace,stats=metrics(calls,trace)))
    return dict(trace=sha(f.read_bytes()),table=sha(c.read_bytes()),windows=result)
def run(i,n,dev,path,seed,sync):
    import torch_npu
    assert dev!='cpu'
    api=torch_npu.profiler
    width=1024
    group=mesh(dev,n)
    xx=payload(i,seed,width,width,dev)
    models={k:wrap(matrices([width]*5,dev),group,k)for k in policies}
    for m in models.values():step(m,xx)
    sync()
    rng=random.Random(seed)
    order=[]
    options=api._ExperimentalConfig(profiler_level=api.ProfilerLevel.Level1)
    with api.profile(activities=[api.ProfilerActivity.CPU,api.ProfilerActivity.NPU],
      record_shapes=True,schedule=api.schedule(wait=0,warmup=1,active=3,repeat=1),
      experimental_config=options,on_trace_ready=api.tensorboard_trace_handler(str(path/'profile')))as profiler:
        for j in range(4):
            names=policies.copy();rng.shuffle(names)
            for name in names:
                sync();dist.barrier();sync()
                with t.profiler.record_function(('course34/'if j else 'warm/')+name):
                    step(models[name],xx);sync()
                if j:order.append(name)
            profiler.step()
    return extract(path,order)
if __name__=='__main__':trial(run)
