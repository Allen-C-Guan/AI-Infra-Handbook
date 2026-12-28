"""Run a bounded local experiment in a new directory."""
import argparse,sys,hashlib,json,os,platform
from pathlib import Path
root=Path(__file__).resolve().parent
def files():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest()for p in sorted(root.iterdir())if p.suffix in ('.py','.txt','.json')}
def main():
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--seed',type=int,default=381)
    p.add_argument('--npu',action='store_true')
    args=p.parse_args()
    d=args.out.resolve()
    d.mkdir()
    os.chdir(d)
    os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
    from requests38 import three,t
    from loops import all_jobs
    t.set_num_threads(1)
    config=dict(seed=args.seed,files=files(),system=platform.machine(),python=sys.version.split()[0],torch=t.__version__,
        commit=t.version.git_version,cpus=sorted(os.sched_getaffinity(0)),threads=t.get_num_threads(),device='cpu')
    dev='cpu'
    if args.npu:
        card=os.getenv('ASCEND_RT_VISIBLE_DEVICES','')
        if not card.isdigit():p.error('assign one idle card')
        import torch_npu as ext
        if t.npu.device_count()!=1:p.error('unexpected visible devices')
        t.npu.set_device(0)
        dev='npu:0'
        config.update(device=t.npu.get_device_name(0),physical=int(card),extension=ext.__version__,revision=ext.version.git_version)
        if '950DT'not in config['device']:p.error('experiment targets 950DT')
    def save(k,v):
        with (d/k).open('x')as f:json.dump(v,f,allow_nan=False,indent=1)
    save('config.json',config)
    save('requests.json',three(dev))
    if args.npu:
        t.npu.synchronize()
        with t.npu.stream(t.npu.Stream()):out=all_jobs(dev,args.seed)
        t.npu.synchronize()
    else:out=all_jobs(dev,args.seed)
    save('loops.json',out)
    print('verified',d.name,dev)
if __name__=='__main__':main()
