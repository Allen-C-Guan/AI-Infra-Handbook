"""Single-host geometry and optional real two-stream branch test."""
import os,sys,json,hashlib,argparse
from pathlib import Path
root=Path(__file__).resolve().parent
def versions():
    return {k:hashlib.sha256((root/k).read_bytes()).hexdigest()for k in ('run.py','geometry.py','fork.py','requirements.txt')}
def main():
    if not __debug__:raise RuntimeError('keep assertions')
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path);p.add_argument('--npu',action='store_true')
    p.add_argument('--seed',type=int,default=441)
    a=p.parse_args();d=a.folder.resolve();d.mkdir();os.chdir(d)
    os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
    import torch as t
    t.set_num_threads(1)
    env=dict(seed=a.seed,versions=versions(),device='cpu',torch=t.__version__,revision=t.version.git_version,
             python=sys.version.split()[0],machine=os.uname().machine,cpus=sorted(os.sched_getaffinity(0)))
    dev='cpu'
    if a.npu:
        import torch_npu as ext
        card=os.environ.get('ASCEND_RT_VISIBLE_DEVICES','')
        if not card.isdigit()or t.npu.device_count()!=1:p.error('assign one idle NPU')
        t.npu.set_device(0)
        t.npu.matmul.allow_hf32=False
        dev='npu:0';env.update(device=t.npu.get_device_name(0),physical=int(card),ext=ext.__version__,extgit=ext.version.git_version,
                              hf32=t.npu.matmul.allow_hf32)
        if '950DT'not in env['device']:p.error('target is 950DT')
    def save(name,r):
        with (d/(name+'.json')).open('x')as f:json.dump(r,f,allow_nan=False,separators=(',',':'))
    save('config',env)
    if a.npu:
        import fork
        save('events',[fork.study(a.seed,power)for power in (22,24)])
    import geometry
    save('geometry',geometry.run(a.seed,dev))
    print('geometry verified',a.seed,dev,flush=True)
if __name__=='__main__':main()
