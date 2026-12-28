"""Use an unused output directory. Each task starts four fresh workers."""
import sys,os,json,hashlib,subprocess,argparse,shutil
from pathlib import Path
base=Path(__file__).resolve().parent
source=['reference','transport','layer','check','bench','window','observe','run']
scripts=[base/(v+'.py') for v in source]+[base.parents[1]/'ch31/lab/world.py']
def hashes():return {v.name:hashlib.sha256(v.read_bytes()).hexdigest()for v in scripts}
def main():
    if not __debug__:raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--seed',type=int,default=501)
    p.add_argument('--npu',action='store_true')
    p.add_argument('--only',nargs='+')
    a=p.parse_args()
    names=['check','bench','window']+(['observe']if a.npu else [])
    jobs=a.only or names
    if set(jobs)-set(names)or len(set(jobs))!=len(jobs):p.error('unexpected task')
    if a.npu:
        ids=os.getenv('ASCEND_RT_VISIBLE_DEVICES','').split(',')
        if len(set(ids))!=4 or len(ids)!=4 or not all(i.isdigit()for i in ids):p.error('four assigned device IDs required')
    out=a.out.resolve()
    out.mkdir()
    (out/'programs.txt').write_text(json.dumps(hashes(),indent=2))
    if a.npu:
        with (out/'topology.txt').open('x')as f:
            subprocess.run(['npu-smi','info','-t','topo'],check=True,stdout=f,timeout=30)
    for name in jobs:
        sandbox=out/(name+'-work')
        with (out/(name+'.log')).open('x')as f:
            env=dict(os.environ,TORCH_DEVICE_BACKEND_AUTOLOAD='0',GLOO_SOCKET_IFNAME='lo',
                 OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
                 TORCH_DISTRIBUTED_DEBUG='OFF',PYTHONPYCACHEPREFIX=str(out/'cache'))
            args=[sys.executable,base/(name+'.py'),sandbox,a.seed,4]
            if a.npu:args+=['--npu']
            subprocess.run(['timeout','--kill-after=10s','800s',*map(str,args)],env=env,cwd=out,stdout=f,stderr=subprocess.STDOUT,check=True)
        shutil.copyfile(sandbox/'result.json',out/(name+'.json'))
        print(name,'complete',flush=True)
if __name__=='__main__':main()
