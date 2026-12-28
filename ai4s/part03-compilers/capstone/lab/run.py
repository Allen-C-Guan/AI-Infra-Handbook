"""Reproduce a new, independent collection. Run verify.py on it with a CPU interpreter."""
from pathlib import Path
import argparse,os,subprocess,sys,shutil
def main():
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('--library',action='store_true',help='requires DeepXDE 1.15.0')
    p.add_argument('--lower',action='store_true',help='also compile and measure native CPU')
    p.add_argument('--npu',action='store_true',help='run the two device clocks only, on an assigned device')
    p.add_argument('--seed',type=int,default=303)
    a=p.parse_args()
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TORCH_DEVICE_BACKEND_AUTOLOAD='0',TORCHINDUCTOR_COMPILE_THREADS='1')
    if a.npu and (a.library or a.lower or not env.get('ASCEND_RT_VISIBLE_DEVICES','').isdigit()):
        p.error('--npu needs a single assigned card, with CPU runs separate')
    d=a.output.resolve();d.mkdir()
    env['TORCHINDUCTOR_CACHE_DIR']=str(d/'cache')
    for k in ('TORCH_LOGS','TORCH_COMPILE_DEBUG','DUMP_GE_GRAPH','TORCHINDUCTOR_FX_GRAPH_CACHE'):env.pop(k,None)
    def task(script,key,*args,folder=False):
        path=d/(key+('-detail'if folder else '.json'))
        with (d/(key+'.log')).open('x')as f:
            subprocess.run([sys.executable,str(Path(__file__).resolve().with_name(script+'.py')),str(path),*map(str,args)],
                cwd=d,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        if folder:shutil.copyfile(path/'result.json',d/(key+'.json'))
        print('verified execution',key,flush=True)
    if not a.npu:
        task('lesson','lesson');task('serve','service');task('reuse','reuse',a.seed)
        if a.library:task('library_test','library')
        if a.lower:task('admit','admit',a.seed,folder=True)
    if a.lower or a.npu:
        flags=['--npu']if a.npu else []
        task('bench','ge'if a.npu else 'cpu',a.seed,*flags,folder=True)
        task('training','train-ge'if a.npu else 'train',a.seed,*flags,folder=True)
if __name__=='__main__':main()
