"""Run the default reader path in separate CPU processes, with a fresh destination."""
from pathlib import Path
import subprocess,os,sys
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    folder=Path(__file__).resolve().parent
    dest=Path(sys.argv[1]).resolve()
    dest.mkdir(exist_ok=False)
    env=dict(os.environ,TORCH_DEVICE_BACKEND_AUTOLOAD='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    for file,tag in [('schema','schema'),('graphs','batch'),('layout','layout'),
                     ('capture','capture'),('format_model','format')]:
        subprocess.run([sys.executable,str(folder/(file+'.py')),str(dest/(tag+'.json'))],check=True,env=env)
    print('CPU trials written',dest)
