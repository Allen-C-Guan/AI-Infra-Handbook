"""Run independent four-process jobs. Keep all rank records and diagnostics."""
from pathlib import Path
import hashlib,os,sys,subprocess,argparse,shutil,json
here=Path(__file__).resolve().parent
jobs=['semantics','operator30','boundary','train','project','packed']
def main():
    if not __debug__:raise RuntimeError('keep assertions enabled')
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    ap.add_argument('--npu',action='store_true')
    ap.add_argument('--seed',type=int,default=301)
    ap.add_argument('--only',nargs='+')
    ap.add_argument('--fftw',action='store_true')
    ap.add_argument('--jax',type=Path,help='full path to the Python of a separate JAX environment')
    a=ap.parse_args()
    if a.npu:
        cards=os.getenv('ASCEND_RT_VISIBLE_DEVICES','').split(',')
        if len(cards)!=4 or len(set(cards))!=4 or not all(x.isdigit()for x in cards):ap.error('four assigned physical card ids required')
        if a.fftw or a.jax:ap.error('separate CPU and accelerator runs')
        names=['device_'+k for k in jobs]+['trace30']
    else:
        names=['layout','exchange']+jobs
        if a.fftw:names+=['fftw']
        if a.jax:names+=['jax0','jax1']
    selected=a.only or names
    if set(selected)-set(names) or len(selected)!=len(set(selected)):ap.error('invalid case')
    root=a.out.resolve();root.mkdir()
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest()for p in sorted(here.iterdir())if p.suffix in ('.c','.py','.txt')}
    (root/'hashes.txt').write_text(json.dumps(hashes,indent=1))
    py=sys.executable
    hostbin=Path(py).parent
    env=dict(os.environ,GLOO_SOCKET_IFNAME='lo',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        MKL_NUM_THREADS='1',TORCH_DEVICE_BACKEND_AUTOLOAD='0',PYTHONPYCACHEPREFIX=str(root/'pycache'),
        JAX_COMPILATION_CACHE_DIR=str(root/'jaxcache'),PATH=str(hostbin)+os.pathsep+os.environ['PATH'])
    for k in selected:
        e=env.copy()
        work=root/(k+'-work')
        output=root/(k+'.json')
        result=work/'result.json'
        if k=='layout':cmd=[py,here/'layout.py',output];result=None
        elif k=='exchange':
            cmd=[hostbin/'mpiexec','-n',4,py,here/'exchange.py',output]
            result=None
        elif k=='fftw':
            cmd=[py,here/'library.py',work];result=work/'fftw.json'
        elif k in ('jax0','jax1'):
            e.update(JAX_PLATFORMS='cpu',XLA_FLAGS='--xla_force_host_platform_device_count=4')
            exe=a.jax.absolute()
            cmd=[exe,here/'pmesh.py',work,k[-1]]
        else:
            prog=k.removeprefix('device_')
            cmd=[py,here/(prog+'.py'),work,a.seed,4]
            if a.npu:cmd.append('--npu')
        with (root/(k+'.log')).open('x')as log:
            subprocess.run(list(map(str,cmd)),env=e,cwd=root,stdout=log,stderr=subprocess.STDOUT,
                           check=True,timeout=600)
        if result is not None:shutil.copyfile(result,output)
        print(k,'complete',flush=True)
if __name__=='__main__':main()
