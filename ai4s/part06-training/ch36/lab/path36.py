"""Trace actual ATen graphs and bracket independent device executions using a disjoint shape."""
from amp import *
import csv
from decimal import Decimal as D
from torch.fx.experimental.proxy_tensor import make_fx
def graph_case(dev,seed):
    data=raw(seed)
    rows={}
    for tag in modes:
        args=inputs(data,dev,tag)
        fn=lambda x,w,b,u:task((x,w,b,u),dev,tag)
        gm=make_fx(fn,tracing_mode='real')(*args)
        def meta(v):
            return [[kind(x.dtype),list(x.shape)]for x in tree_leaves(v)if t.is_tensor(x)]
        nodes=[[v.name,str(v.target),[n.name for n in v.all_input_nodes],meta(v.meta.get('val'))]for v in gm.graph.nodes if v.op in ('placeholder','call_function')]
        out=gm(*args)
        ref=fn(*args)
        gap={}
        for name in out:
            gap[name]=error(out[name],ref[name])
            t.testing.assert_close(out[name],ref[name],rtol=1e-4,atol=1e-5)
        rows[tag]=dict(nodes=nodes,gap=gap)
    return rows
def extract(folder):
    f,=folder.rglob('kernel_details.csv')
    with f.open()as src:
        rows=sorted(csv.DictReader(src),key=lambda v:D(v['Start Time(us)']))
    body=[[r[s]for s in ('Type','Input Shapes','Input Data Types','Output Data Types','Duration(us)','Stream ID','HF32 Eligible')]for r in rows]
    markers=[i for i,r in enumerate(body)if 'MatMul'in r[0]and '64,64'in r[1]]
    assert len(markers)==len(modes)+1,markers
    return dict(sha=sha(f.read_bytes()),markers=[body[i]for i in markers],
        items={k:body[a+1:b]for k,a,b in zip(modes,markers[:-1],markers[1:],strict=True)})
def profile(dev,seed,path):
    import torch_npu
    api=torch_npu.profiler
    data={k:inputs(raw(seed),dev,k)for k in modes}
    z=t.eye(64,device=dev)
    def mark():
        sync(dev);t.mm(z,z);sync(dev)
    for k in modes:task(data[k],dev,k)
    mark()
    with api.profile(activities=[api.ProfilerActivity.CPU,api.ProfilerActivity.NPU],
           record_shapes=True,schedule=api.schedule(wait=0,warmup=1,active=1,repeat=1),
           experimental_config=api._ExperimentalConfig(profiler_level=api.ProfilerLevel.Level1),
           on_trace_ready=api.tensorboard_trace_handler(str(path.resolve())))as prof:
        for _ in range(2):
            for k in modes:
                mark()
                task(data[k],dev,k)
            mark()
            prof.step()
    return extract(path)
if __name__=='__main__':
    dev=select('--npu'in sys.argv);seed=int(sys.argv[2])
    if 'profile'in sys.argv:save(sys.argv[1],profile(dev,seed,Path(sys.argv[3])))
    else:save(sys.argv[1],graph_case(dev,seed))
