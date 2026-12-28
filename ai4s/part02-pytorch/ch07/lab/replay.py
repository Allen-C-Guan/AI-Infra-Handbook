"""Re-run the whole CPU experiment suite in a new directory; optionally compare to a previous full run."""
from pathlib import Path
import hashlib,json,sys,subprocess,tempfile,os
here=Path(__file__).resolve().parent
work=here.parent/'work'
work.mkdir(exist_ok=True)
d=Path(tempfile.mkdtemp(prefix='replica-',dir=work))
print('Output:',d,flush=True)
env=dict(os.environ,TORCH_DEVICE_BACKEND_AUTOLOAD='0',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
for name,args in [('check',['--out',d]),('overloads',[d/'overloads.json']),('branches',[d/'branches.json']),('budget',[d/'budget.json']),('compare',[d/'compare.json']),('attribution',[d/'attribution.json']),('select_path',[d/'paths.json']),('device',['--device','cpu','--out',d/'fp32.json'])]:
    subprocess.run([sys.executable,here/(name+'.py'),*args],env=env,check=True)
def read(p,n):return json.loads((p/(n+'.json')).read_text())
orig=Path(sys.argv[1]) if len(sys.argv)>1 else None
from owners import timeline
mismatches=[]
for policy,events in read(d,'events').items():
    peak=max(r['live'] for r in timeline(events))
    assert peak==read(d,'summary')['memory'][policy]['peak']
for key in ('full','immediate','cut','deferred'):
    if orig is None:break
    o=read(orig,'summary');r=read(d,'summary')
    a,b=o['memory'][key],r['memory'][key]
    if (a['peak'],a['nonparam_requests'])!=(b['peak'],b['nonparam_requests']):
        mismatches.append(key)
    if abs(o['correctness'][key]['relative']-r['correctness'][key]['relative'])>1e-9:mismatches.append(key+'_gradient')
if orig is not None:print('new host or configuration changes:',mismatches)
print('raw traces, not timing guarantees:',d)
