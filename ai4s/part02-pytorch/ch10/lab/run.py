"""Reproduce the CPU study in fresh processes with one output directory."""
import argparse,sys,subprocess,os
from pathlib import Path
def main():
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser()
    p.add_argument('new',type=Path)
    p.add_argument('--cpp',action='store_true')
    p.add_argument('--inductor',action='store_true')
    p.add_argument('--seed',type=int,default=2010)
    a=p.parse_args();d=a.new.resolve();d.mkdir()
    env=dict(os.environ,TORCH_DEVICE_BACKEND_AUTOLOAD='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        MKL_NUM_THREADS='1',TORCHINDUCTOR_COMPILE_THREADS='1',TORCHINDUCTOR_CACHE_DIR=str(d/'cache'))
    def run(file,*args):
        subprocess.run([sys.executable,Path(__file__).with_name(file+'.py'),*map(str,args)],env=env,check=True)
    for file,target in [('oracle','fixtures'),('bounds','bounds'),('testing','tests'),('shared','shared'),('force','force'),
                        ('shapes','shapes'),('partition','graphs'),('plan','plan')]:run(file,d/(target+'.json'))
    cpp=[]
    if a.cpp:
        run('extension',d/'ext')
        cpp.append(d/'ext/row_cpu.so')
    run('observe',d/'events.json',*cpp)
    if a.inductor:run('compile_cpu',d/'compiled.json')
    for route in ('prepared','composite'):run('device','cpu',route,d/(route+'.jsonl'))
    run('compare',d/'timing.json',a.seed,*cpp)
    print('Completed independent CPU suite',d)
if __name__=='__main__':main()
