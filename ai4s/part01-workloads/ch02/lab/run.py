"""Create a fresh replay. The default route never tries to initialize an accelerator."""
import sys,os,subprocess,json
from pathlib import Path
d=Path(sys.argv[1])
here=Path(__file__).resolve().parent
env=dict(os.environ,TORCH_DEVICE_BACKEND_AUTOLOAD='0',OMP_NUM_THREADS='1',
         OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
def run(k,*args):subprocess.run([sys.executable,here/(k+'.py'),*args],env=env,check=True)
run('replay',d)
run('validity',d/'path.json')
for ids in ('AB','CD'):
    run('preflight','--ids',ids,'--out',d/(ids+'.jsonl'))
if '--quick' not in sys.argv[2:]:run('metadata',d/'time.json')
print('Results in',d)
