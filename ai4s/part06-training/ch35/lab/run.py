"""Re-create the CPU, JAX or NPU series. Use a fresh directory."""
from pathlib import Path
import argparse,os,sys,json,subprocess,hashlib
base=Path(__file__).resolve().parent
def versions():
    return {f.name:hashlib.sha256(f.read_bytes()).hexdigest()for f in sorted(base.iterdir())if f.suffix in ('.py','.txt')}
def main():
    if not __debug__:raise RuntimeError('keep assertions enabled')
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('--seed',type=int,default=351)
    p.add_argument('--mode',choices=['host','device','jax'],default='host')
    p.add_argument('--only',choices=['local','halo'])
    a=p.parse_args()
    folder=a.output.resolve()
    dev=a.mode=='device'
    if dev:
        ids=os.environ.get('ASCEND_RT_VISIBLE_DEVICES','').split(',')
        if len(ids)!=2 or len(set(ids))!=2 or not all(v.isdigit()for v in ids):p.error('select two available 950DT devices')
    if a.only and a.mode=='jax':p.error('jax is a standalone trial')
    folder.mkdir()
    with (folder/'programs.txt').open('x')as f:json.dump(dict(seed=a.seed,mode=a.mode,versions=versions(),only=a.only,
        cpus=sorted(os.sched_getaffinity(0)),ports=os.environ.get('HCCL_NPU_SOCKET_PORT_RANGE')if dev else None),f)
    if dev:
        with (folder/'topology.txt').open('x')as f:subprocess.run(['npu-smi','info','-t','topo'],check=True,timeout=30,stdout=f)
    def go(k,*args):
        env=dict(os.environ,TORCH_DEVICE_BACKEND_AUTOLOAD='0',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
            OMP_NUM_THREADS='1',GLOO_SOCKET_IFNAME='lo',TORCH_DISTRIBUTED_DEBUG='OFF',
            PYTHONPYCACHEPREFIX=str(folder/'pycache'),TORCHINDUCTOR_CACHE_DIR=str(folder/'compile'))
        cmd=[sys.executable,base/(k+'.py'),*args]
        if dev:cmd.append('--npu')
        with (folder/(k+'.log')).open('x')as f:
            subprocess.run(['timeout','--kill-after=12s','840s',*map(str,cmd)],check=True,cwd=folder,
                         stdout=f,stderr=subprocess.STDOUT,env=env)
        print(a.mode,k,'complete',flush=True)
    if a.mode=='jax':go('residuals',folder/'jax.json');return
    if a.only!='halo':go('local',folder,a.seed)
    if a.only!='local':
        go('halo',folder/'pair',a.seed,2)
        name='device_halo.json'if dev else 'halo.json'
        with (folder/name).open('x')as f:json.dump(json.loads((folder/'pair/result.json').read_text()),f,allow_nan=False)
if __name__=='__main__':main()
