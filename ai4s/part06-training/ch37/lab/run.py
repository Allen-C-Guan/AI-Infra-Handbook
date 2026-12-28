"""Rebuild the score, forecast example, local measurements, and real two-rank exchange."""
import argparse,sys,json,os,subprocess
from extract import *
def versions():
    return {f.name:sha(f.read_bytes())for f in sorted(base.iterdir()) if f.suffix in ('.py','.txt','.json')}
def main():
    if not __debug__:raise RuntimeError('keep assertions on')
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('--seed',type=int,default=371)
    p.add_argument('--npu',action='store_true')
    p.add_argument('--events',action='store_true')
    a=p.parse_args();d=a.output.resolve()
    if a.npu and a.events:p.error('events only uses a host')
    if a.npu:
        devs=os.environ.get('ASCEND_RT_VISIBLE_DEVICES','').split(',')
        if len(set(devs))!=2 or len(devs)!=2 or not all(v.isdigit()for v in devs):p.error('two physical devices required')
    d.mkdir()
    jobs=['local','axis']if a.npu else ['replay','weather']+([]if a.events else ['local','axis'])
    save(d/'programs.txt',dict(versions=versions(),seed=a.seed,npu=a.npu,jobs=jobs,cpus=sorted(os.sched_getaffinity(0)),
         ports=os.environ.get('HCCL_NPU_SOCKET_PORT_RANGE')if a.npu else None))
    if a.npu:
        with (d/'topology.txt').open('x')as f:subprocess.run(['npu-smi','info','-t','topo'],stdout=f,check=True,timeout=20)
    for name in jobs:
        prefix='device_'if a.npu else ''
        out=d/(prefix+name+'.json')
        if name in ('weather','replay'):args=[out]
        if name=='local':args=[out,a.seed]
        if name=='axis':args=[d/'pair',a.seed,2]
        if a.npu:args.append('--npu')
        env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                 TORCH_DEVICE_BACKEND_AUTOLOAD='0',GLOO_SOCKET_IFNAME='lo',TORCH_DISTRIBUTED_DEBUG='OFF',
                 PYTHONPYCACHEPREFIX=str(d/'cache'))
        cmd=[sys.executable,base/(name+'.py'),*args]
        with (d/(name+'.log')).open('x')as f:
            subprocess.run(['timeout','--kill-after=12s','780s',*map(str,cmd)],cwd=d,env=env,
                 stdout=f,stderr=subprocess.STDOUT,check=True)
        if name=='axis':save(out,load(d/'pair/result.json'))
        print(name,'complete',flush=True)
if __name__=='__main__':main()
