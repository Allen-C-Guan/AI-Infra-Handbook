"""Numerical checks and delivery times. Run each mode in its own new directory."""
import os,sys,subprocess,json,argparse,hashlib
from pathlib import Path
base=Path(__file__).resolve().parent
def versions():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest()for p in sorted(base.iterdir())if p.suffix in ('.txt','.py')}
def main():
    if not __debug__:raise RuntimeError('run with assertions')
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--seed',type=int,default=361)
    p.add_argument('--npu',action='store_true')
    p.add_argument('--only',nargs='+',choices=['rounding','amp','fx','fields','islands','train','trace'])
    a=p.parse_args()
    folder=a.folder.resolve();folder.mkdir()
    if a.npu and not os.getenv('ASCEND_RT_VISIBLE_DEVICES','').isdigit():p.error('select one idle 950DT')
    names=['rounding','amp','fx','fields','islands','train']+(['trace']if a.npu else [])
    if a.only and set(a.only)-set(names):p.error('trace requires --npu')
    modes=[k for k in names if not a.only or k in a.only]
    info=dict(seed=a.seed,npu=a.npu,versions=versions(),cpus=sorted(os.sched_getaffinity(0)),jobs=modes)
    with (folder/'programs.txt').open('x')as f:json.dump(info,f)
    if a.npu:
        with (folder/'topology.txt').open('x')as f:subprocess.run(['npu-smi','info','-t','topo'],stdout=f,timeout=30,check=True)
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             PYTHONPYCACHEPREFIX=str(folder/'pycache'),TORCH_DEVICE_BACKEND_AUTOLOAD='0')
    args=[sys.executable,base/'session.py',folder]
    with (folder/'run.log').open('x')as f:
        subprocess.run(['timeout','--kill-after=12s','700s',*map(str,args)],cwd=folder,env=env,check=True,stdout=f,stderr=subprocess.STDOUT)
    assert len(list(folder.glob('*.json')))==len(modes)
    print(folder.name,len(modes),'records',flush=True)
if __name__=='__main__':main()
