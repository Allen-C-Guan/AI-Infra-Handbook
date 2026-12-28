"""A separate trace per schedule avoids cutting a device task at a host range boundary."""
from handoff import *
import csv
from decimal import Decimal as D

def extract(folder):
    f,=folder.rglob('trace_view.json')
    c=f.with_name('kernel_details.csv')
    with c.open()as fd:tasks=sorted(csv.DictReader(fd),key=lambda r:D(r['Start Time(us)']))
    records=sorted((v for v in json.loads(f.read_text(),parse_float=str)if v.get('ph')=='X'),key=lambda r:D(r['ts']))
    marks=[z for z in records if z['name'].startswith('lesson32/')]
    assert len(marks)==24
    host=D(marks[0]['ts']);device=D(tasks[0]['Start Time(us)'])
    mapping=[(z['name'],str(D(z['ts'])-host),str(z['dur']))for z in marks]
    selected=[]
    for r in records:
        name=r['name']
        if name.startswith(('MEMCPY_ASYNC','AscendCL@aclrtMemcpyAsync','acl_memcpy_host_to_device','EVENT WAIT','EVENT RECORD','aten::copy_','aten::to','aclnnInplaceCopy','aclrtMemcpy')):
            args=r.get('args',{})
            selected.append([name,str(D(r['ts'])-host),str(r['dur']),args.get('Physic Stream Id'),args.get('Task Id'),args.get('connection_id')])
    rows=[[z['Type'],str(D(z['Start Time(us)'])-device),z['Duration(us)'],z['Input Shapes'],z['Stream ID']]for z in tasks]
    return dict(host=mapping,events=selected,tasks=rows,device_zero_minus_host=str(device-host),
                trace=digest(f.read_bytes()),table=digest(c.read_bytes()))
def run(folder,seed):
    torch.set_num_threads(1)
    api,dev,info=backend('npu')
    import torch_npu
    pr=torch_npu.profiler
    source,want=truth(manifest(seed)[:6*batch])
    locked=[(x.pin_memory(),j,s)for x,j,s in source]
    resident=[(x.to(dev),j,s)for x,j,s in source]
    flow=Flow(api,dev)
    options=pr._ExperimentalConfig(profiler_level=pr.ProfilerLevel.Level1)
    result={}
    for mode in ('loader_pin','side','resident'):
        q=folder/mode
        values={'loader_pin':locked,'side':source,'resident':resident}[mode]
        flow.run(values,mode,want)
        with pr.profile(activities=[pr.ProfilerActivity.CPU,pr.ProfilerActivity.NPU],record_shapes=True,
                        schedule=pr.schedule(wait=0,warmup=1,active=1,repeat=1),
                        experimental_config=options,on_trace_ready=pr.tensorboard_trace_handler(str(q)))as prof:
            for j in range(2):
                flow.run(values,mode,want,mark=bool(j))
                prof.step()
        result[mode]=extract(q)
    return dict(seed=seed,environment=info,cases=result)
if __name__=='__main__':save(sys.argv[3],run(Path(sys.argv[1]),int(sys.argv[2])))
