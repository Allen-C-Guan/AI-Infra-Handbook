"""One clean process per probe, with all build products inside the chosen output root."""
from pathlib import Path
import os,sys,argparse,subprocess
def main():
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    p.add_argument('--timing',action='store_true')
    p.add_argument('--seed',type=int,default=1113)
    args=p.parse_args()
    dest=args.dest.resolve();dest.mkdir()
    env=dict(os.environ,TORCH_DEVICE_BACKEND_AUTOLOAD='0',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',
       OPENBLAS_NUM_THREADS='1',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',JAX_ENABLE_COMPILATION_CACHE='0',
       TORCHINDUCTOR_COMPILE_THREADS='1',TORCHINDUCTOR_CACHE_DIR=str(dest/'cache'))
    for module in ['oracle','eager','torchscan','jaxring','control','jstop','solve']+(['timing']if args.timing else []):
        c=[sys.executable,str(Path(__file__).with_name(module+'.py')),str(dest/(module+'.json'))]
        if module=='timing':c.append(str(args.seed))
        with (dest/(module+'.log')).open('x')as log:
            subprocess.run(c,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        print('completed',module,flush=True)
if __name__=='__main__':main()
