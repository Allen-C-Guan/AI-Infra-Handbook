"""Run the CPU-only chapter in fresh processes. Default excludes optional source and compiler builds."""
import os,sys,subprocess,argparse
from pathlib import Path
def main():
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser()
    p.add_argument('new',type=Path)
    p.add_argument('--seed',type=int,default=2808)
    p.add_argument('--explicit-inductor',action='store_true')
    p.add_argument('--physicsnemo',type=Path)
    a=p.parse_args();folder=a.new.resolve();folder.mkdir()
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
             TORCH_DEVICE_BACKEND_AUTOLOAD='0',TORCHINDUCTOR_COMPILE_THREADS='1',
             TORCHINDUCTOR_CACHE_DIR=str(folder/'inductor_cache'))
    def run(file,*args):
        subprocess.run([sys.executable,Path(__file__).with_name(file+'.py'),*map(str,args)],check=True,env=env)
    for f in ['seeds','mixed','effects','blocks','memory','traffic','build']:run(f,folder/(f+'.json'))
    if a.physicsnemo:run('informer',a.physicsnemo,folder/'informer.json')
    run('device','cpu',folder/'cpu.jsonl')
    run('scan',folder/'scan.json',a.seed)
    if a.explicit_inductor:run('inductor',folder/'inductor.json',a.seed)
    print('CPU suite complete',folder)
if __name__=='__main__':main()
