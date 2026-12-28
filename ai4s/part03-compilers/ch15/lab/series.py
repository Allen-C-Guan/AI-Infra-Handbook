"""Collect independent processes. A case never borrows a compiled callable from a neighbor."""
from pathlib import Path
import sys,json,subprocess,os,random
def run(data,folder,seed,kind,blocks):
    assert __debug__
    folder=folder.resolve();folder.mkdir()
    paths=['eager','static','auto','dynamic','marked','bucket']
    programs=[('seven',k)for k in paths]if kind in ('cpu','npu')else [(tag,k)for tag in ('cycle','clustered','sorted')for k in ('static','auto','bucket')]
    if kind=='npu-order':programs=[('cycle',k) for k in paths]
    if kind=='short':programs=[('seven',k)for k in ['static','dynamic','marked','bucket']]
    device='npu' if kind.startswith('npu')else 'cpu'
    random.Random(seed).shuffle(programs)
    aggregate={}
    for policy,k in programs:
        name=policy+'_'+k
        out=folder/(name+'.json')
        n=blocks if policy=='seven'and k in ('static','dynamic','auto','marked')else 0
        env=dict(os.environ,TORCH_DEVICE_BACKEND_AUTOLOAD='0',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                 OPENBLAS_NUM_THREADS='1',TORCHINDUCTOR_COMPILE_THREADS='1',TORCHINDUCTOR_FX_GRAPH_CACHE='0')
        env.pop('TORCH_LOGS',None)
        cmd=[sys.executable,str(Path(__file__).with_name('measure.py')),str(data),str(out),k,str(seed),device,str(n),policy]
        with out.with_suffix('.log').open('x')as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,env=env)
        aggregate[name]=json.loads(out.read_text())
        print(name,len(aggregate[name]['metrics']),flush=True)
    with (folder/'result.json').open('x')as f:json.dump(aggregate,f,indent=1,allow_nan=False)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4],int(sys.argv[5]))
