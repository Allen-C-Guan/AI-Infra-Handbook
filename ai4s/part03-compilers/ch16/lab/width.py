"""Two dtype specializations of ONE callable. Reverse discovery order in the second process."""
from tasks import initialize,extract
from program import *
import random,time,statistics
def host(folder):
    from decimal import Decimal
    trace=json.loads(next(folder.rglob('trace_view.json')).read_text(),parse_float=str)
    rows=[r for r in trace if r.get('ph')=='X' and r.get('cat')=='cpu_op']
    spans={}
    for s in rows:
        if not s['name'].startswith('ch16/'):continue
        a=Decimal(s['ts']);b=a+Decimal(s['dur'])
        spans[s['name'][5:]]=[[r['name'],str(Decimal(r['ts'])-a),str(r['dur'])]
            for r in sorted(rows,key=lambda z:Decimal(z['ts'])) if a<=Decimal(r['ts'])<b]
    return spans
def main(root,seed_number):
    root=root.resolve();root.mkdir()
    air,ext=initialize()
    (b,x,i),_,ref=setup('direct64','npu:0')
    narrow=i.int()
    received=[]
    backend=air.get_npu_backend()
    def emit(g,values):
        received.append([str(v.dtype) for v in values])
        return backend(g,values)
    f=t.compile(direct,backend=emit,fullgraph=True,dynamic=False)
    def run(k):
        return f(b,x, i if k=='wide' else narrow if k=='early' else i.int())
    def check(y):
        result(dict(y=y),(b,x,i),ref)
    keys=['wide','early']
    if seed_number%2==0:keys.reverse()
    keys+=['late']
    wait=t.npu.synchronize
    z=dict(seed=seed_number,first=keys.copy(),graphs=received)
    for k in keys:
        y=run(k);wait();check(y);del y
    pr=ext.profiler
    with pr.profile(activities=[pr.ProfilerActivity.CPU,pr.ProfilerActivity.NPU],record_shapes=True,
                    on_trace_ready=pr.tensorboard_trace_handler(str(root/'trace'))):
        for k in keys:
            with t.profiler.record_function('ch16/'+k):
                y=run(k);wait()
            check(y);del y
    z.update(extract(root/'trace'))
    z['host']=host(root/'trace')
    rng=random.Random(seed_number)
    series=z['series']={k:[]for k in keys};z['orders']=[]
    for r in range(-8,81):
        rng.shuffle(keys)
        if r>=0:z['orders'].append(keys.copy())
        for k in keys:
            a=time.perf_counter_ns();v=run(k);b0=time.perf_counter_ns();wait();c=time.perf_counter_ns()
            check(v);del v
            if r>=0:series[k].append([(b0-a)*.001,(c-a)*.001])
    assert len(received)==2,received
    for k in keys:
        print('WIDTH',k,[statistics.median(x)for x in zip(*series[k])],[e['name']for e in z['tasks'] if e['case']==k],flush=True)
    dump(root/'result.json',z)
if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
