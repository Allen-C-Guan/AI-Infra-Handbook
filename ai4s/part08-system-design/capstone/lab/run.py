from survey import *
import argparse,os,sys
if not __debug__:raise RuntimeError('assertions required')
p=argparse.ArgumentParser();p.add_argument('out',type=Path)
p.add_argument('--seed',type=int,required=True);p.add_argument('--npu',action='store_true')
a=p.parse_args();out=a.out.resolve();out.mkdir();os.chdir(out)
t.set_num_threads(1)
v=dict(seed=a.seed,torch=t.__version__,revision=t.version.git_version,device='cpu',
    python=sys.version.split()[0],numpy=np.__version__,cpus=sorted(os.sched_getaffinity(0)),
    program={k:sha((root/k).read_bytes())for k in ('run.py','survey.py','policy.json','requirements.txt')})
dev='cpu';sync=lambda:None
if a.npu:
    import torch_npu
    i=os.environ.get('ASCEND_RT_VISIBLE_DEVICES','')
    assert i.isdigit()and t.npu.device_count()==1
    t.npu.set_device(0);dev='npu:0';sync=t.npu.synchronize
    name=t.npu.get_device_name(0);assert '950DT'in name
    v.update(device=name,physical=int(i),ext=torch_npu.__version__)
v.update(examples=examples(dev))
v.update(experiments=[bench(a.seed,r,dev,sync)for r in [64,1]])
with open('result.json','x')as f:json.dump(v,f,separators=(',',':'),allow_nan=False)
print('collected',dev,a.seed)
