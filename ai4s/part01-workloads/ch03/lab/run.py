"""Reader replay. Fresh process per group, and all devices other than CPU are opt-in."""
import sys,os,subprocess
from pathlib import Path
here=Path(__file__).resolve().parent
target=Path(sys.argv[1])
target.mkdir(parents=True,exist_ok=False)
env=dict(os.environ,TORCH_DEVICE_BACKEND_AUTOLOAD='0',OMP_NUM_THREADS='1',
         OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
def run(name,*args):
    subprocess.run([sys.executable,here/(name+'.py'),*args],env=env,check=True)
run('flow',target/'flow.json')
run('device','cpu',target/'device.json')
if '--quick' not in sys.argv[2:]:
    run('measure',target/'time.json')
    run('route',target/'route.json')
run('record',target)
print(target,'ready')
