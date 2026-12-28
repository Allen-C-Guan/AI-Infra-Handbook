"""Start a fresh pair. Limit CPU and accelerator allocation outside this program."""
from pathlib import Path
import sys,subprocess,json,hashlib,os,argparse
base=Path(__file__).resolve().parent
def versions():
    return {k:hashlib.sha256((base/k).read_bytes()).hexdigest() for k in
          ('source.py','workload.py','step.py','world.py','run.py','requirements.txt')}
def main():
    if not __debug__:raise RuntimeError('keep assertions enabled')
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('--seed',type=int,default=601)
    p.add_argument('--npu',action='store_true')
    a=p.parse_args()
    d=a.output.resolve();d.mkdir()
    if a.npu:
        ids=os.environ.get('ASCEND_RT_VISIBLE_DEVICES','').split(',')
        if len(ids)!=2 or len(set(ids))!=2 or not all(v.isdigit() for v in ids):p.error('choose two idle devices')
        with (d/'topology.txt').open('x')as f:subprocess.run(['npu-smi','info','-t','topo'],stdout=f,check=True,timeout=20)
    env=dict(os.environ,TORCH_DEVICE_BACKEND_AUTOLOAD='0',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
             PYTHONPYCACHEPREFIX=str(d/'pycache'),GLOO_SOCKET_IFNAME='lo',TORCH_DISTRIBUTED_DEBUG='OFF')
    with (d/'programs.txt').open('x')as f:json.dump(dict(files=versions(),npu=a.npu,seed=a.seed,
        cpus=sorted(os.sched_getaffinity(0)),ports=os.environ.get('HCCL_NPU_SOCKET_PORT_RANGE')if a.npu else None),f)
    cmd=[sys.executable,base/'workload.py',d/'workers',a.seed,2]
    if a.npu:cmd.append('--npu')
    with (d/'run.log').open('x')as f:
        subprocess.run(['timeout','--kill-after=12s','700s',*map(str,cmd)],cwd=d,env=env,
            stdout=f,stderr=subprocess.STDOUT,check=True)
    result=json.loads((d/'workers/result.json').read_text())
    result['config']=json.loads((d/'programs.txt').read_text())
    for i,v in enumerate(result['ranks']):assert v==json.loads((d/'workers'/f'rank{i}.json').read_text())
    with (d/'report.json').open('x')as f:json.dump(result,f,allow_nan=False,separators=(',',':'))
    print(d.name,'ok',flush=True)
if __name__=='__main__':main()
