"""CPU-only reader entry. Upstream source and torch_npu probes are opt-in and separately documented."""
from pathlib import Path
import sys,os,subprocess
dest=Path(sys.argv[1])
dest.mkdir(parents=True,exist_ok=False)
root=Path(__file__).resolve().parent
env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
         PYTHONDONTWRITEBYTECODE='1',TORCH_DEVICE_BACKEND_AUTOLOAD='0',JAX_PLATFORMS='cpu')
def launch(name,*args):
    subprocess.run([sys.executable,root/(name+'.py'),*args],check=True,env=env)
launch('ops',dest/'ops.json')
launch('graphs',dest/'graphs.json')
launch('device','cpu',dest/'device.jsonl')
if '--quick' not in sys.argv[2:]:
    launch('xla',dest)
    launch('library',dest/'library.json')
    launch('compare',dest/'timing.json')
    if '--repeat' in sys.argv[2:]:launch('replicate',dest/'repeats.json')
print('PASS',dest)
