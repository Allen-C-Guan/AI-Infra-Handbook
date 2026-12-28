"""Capture deterministic plans, fixed-plan replay and wall-clock arrivals in separate records."""
import os,sys,hashlib,json,argparse
from pathlib import Path
root=Path(__file__).resolve().parent
def versions():
    return {x.name:hashlib.sha256(x.read_bytes()).hexdigest()for x in sorted(root.iterdir())if x.suffix in ('.py','.json','.txt')}
def execute():
    if not __debug__:raise RuntimeError('assertions required')
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('--npu',action='store_true')
    p.add_argument('--seed',type=int,default=401)
    a=p.parse_args();seed=a.seed
    d=a.output.resolve();d.mkdir()
    os.chdir(d)
    def save(k,r):
        with (d/(k+'.json')).open('x')as f:json.dump(r,f,allow_nan=False,separators=(',',':'))
    os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
    from field import full_check,fixed_cost,live,t,np
    from cases import review
    t.set_num_threads(1)
    cfg=dict(seed=seed,files=versions(),python=sys.version.split()[0],torch=t.__version__,device='cpu',
         commit=t.version.git_version,numpy=np.__version__,cpus=sorted(os.sched_getaffinity(0)),machine=os.uname().machine)
    dev='cpu'
    if a.npu:
        card=os.environ.get('ASCEND_RT_VISIBLE_DEVICES','')
        if not card.isdigit():p.error('assign one idle device')
        import torch_npu as ext
        if t.npu.device_count()!=1:p.error('expect a single device')
        t.npu.set_device(0);dev='npu:0'
        cfg.update(device=t.npu.get_device_name(0),physical=int(card),ext=ext.__version__,revision=ext.version.git_version)
        if '950DT'not in cfg['device']:p.error('device experiment targets 950DT')
    save('config',cfg)
    report=review();traces=report['traces']
    if not a.npu:save('queue',report)
    save('fields',full_check(traces,dev,seed))
    save('fixed',fixed_cost(traces,dev,seed,512))
    for ns in (250000,1000000):save('wall'+str(ns//1000),live(traces,dev,seed,512,unit=ns))
    if not a.npu:
        from compile40 import verify
        save('compile',verify(traces))
    print('all paths verified',seed,dev)
if __name__=='__main__':execute()
