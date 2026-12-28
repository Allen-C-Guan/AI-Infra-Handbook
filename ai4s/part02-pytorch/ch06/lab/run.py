"""New CPU reader path, one independent process per probe."""
from pathlib import Path
import sys,os,subprocess,argparse
def main():
    if not __debug__:raise RuntimeError('enable assertions')
    parser=argparse.ArgumentParser()
    parser.add_argument('dest',type=Path)
    parser.add_argument('--cpp',action='store_true')
    parser.add_argument('--seed',type=int,default=306)
    a=parser.parse_args()
    d=a.dest.resolve();d.mkdir()
    home=Path(__file__).resolve().parent
    env=dict(os.environ,TORCH_DEVICE_BACKEND_AUTOLOAD='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    def run(name,*args):
        subprocess.run([sys.executable,str(home/(name+'.py')),*map(str,args)],env=env,check=True)
    run('observe',d/'trace.json')
    run('keys',d/'keys.json')
    run('gen',d/'gen.json',d)
    run('grad',d/'grad.json')
    run('device','cpu',d/'timeline')
    if a.cpp:run('compiled',d)
    run('route',d/'route.json',a.seed)
    print('CPU records at',d)
if __name__=='__main__':main()
