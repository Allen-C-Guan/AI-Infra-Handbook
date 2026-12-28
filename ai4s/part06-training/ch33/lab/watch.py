"""Observe the default DDP reducer without a communication hook. Distinguish the mass reduction."""
from gradient import *
import random
from decimal import Decimal as D
def run(i,n,dev,path,seed,sync):
    model,state=setup(dev)
    micro=[[[0],[]],[[1,2],[3]]][i]
    names=['last','all','back_only']
    order=[]
    rng=random.Random(seed)
    if dev=='cpu':
        pr=t.profiler;params=dict(activities=[pr.ProfilerActivity.CPU])
    else:
        import torch_npu
        pr=torch_npu.profiler
        params=dict(activities=[pr.ProfilerActivity.CPU,pr.ProfilerActivity.NPU],
                    experimental_config=pr._ExperimentalConfig(profiler_level=pr.ProfilerLevel.Level1),
                    on_trace_ready=pr.tensorboard_trace_handler(str(path/'profile')))
    with pr.profile(**params,record_shapes=True)as prof:
        for epoch in range(3):
            rng.shuffle(names)
            for tag in names:
                order.append(tag)
                with t.profiler.record_function('trial33/'+tag):
                    row=physical(model,state,dev,micro,'site','global',tag)
                    sync()
                assert near(row['grad'],.75)
    if dev=='cpu':
        f=path/'events.json'
        prof.export_chrome_trace(str(f))
        data=json.loads(f.read_text(),parse_float=str)['traceEvents']
    else:
        f,=(path/'profile').rglob('trace_view.json')
        data=json.loads(f.read_text(),parse_float=str)
    items=sorted((v for v in data if v.get('ph')=='X'and v['name'].startswith(('trial33/','c10d::','gloo:','hcom_','Hccl','torch::distributed::reducer','autograd::engine::evaluate_function: torch::autograd::AccumulateGrad'))),key=lambda v:D(v['ts']))
    windows=[e for e in items if e['name'].startswith('trial33/')]
    assert [e['name'][8:]for e in windows]==order
    rows=[]
    for w,k in zip(windows,order):
        a=D(w['ts']);z=a+D(w['dur'])
        ev=[[e['name'],str(D(e['ts'])-a),str(e['dur']),e.get('args',{}).get('count')] for e in items
                if a<=D(e['ts'])<z and not e['name'].startswith('trial33/')]
        rows.append(dict(kind=k,events=ev))
    hw=[[e['name'],e.get('args',{}).get('count')] for e in items if e['name'].startswith(('hcom_','gloo:'))]
    return dict(order=order,windows=rows,raw=sha(f.read_bytes()),backend=hw)
if __name__=='__main__':trial(run)
