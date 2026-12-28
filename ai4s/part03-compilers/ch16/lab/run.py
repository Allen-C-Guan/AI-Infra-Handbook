"""Use fresh processes and retain full local diagnostics. No automatic hardware selection."""
from pathlib import Path
import argparse,sys,os,subprocess,shutil
def main():
    if not __debug__:raise RuntimeError('keep assertions on')
    p=argparse.ArgumentParser()
    p.add_argument('directory',type=Path)
    p.add_argument('--npu',action='store_true',help='only on one assigned NPU')
    p.add_argument('--lower',action='store_true',help='also run Inductor on CPU')
    p.add_argument('--timing',action='store_true')
    p.add_argument('--seed',type=int,default=161,help='even numbers reverse dtype discovery in width')
    a=p.parse_args()
    root=a.directory.resolve();root.mkdir()
    env=dict(os.environ,TORCH_DEVICE_BACKEND_AUTOLOAD='0',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
          TORCHINDUCTOR_FX_GRAPH_CACHE='0',TORCHINDUCTOR_COMPILE_THREADS='1',TORCHINDUCTOR_CACHE_DIR=str(root/'cache'))
    for key in ('TORCH_LOGS','TORCHINDUCTOR_AUTOGRAD_CACHE','DUMP_GE_GRAPH','DUMP_GRAPH_PATH','DUMP_GRAPH_LEVEL'):env.pop(key,None)
    def run(name,*args,log=None):
        with (root/((log or name)+'.log')).open('x')as f:
            subprocess.run([sys.executable,str(Path(__file__).resolve().with_name(name+'.py')),*map(str,args)],
                cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        print('finished',log or name,flush=True)
    def folder(name,tag,*args):
        d=root/(tag+'-detail')
        run(name,d,*args,log=tag)
        shutil.copyfile(d/'result.json',root/(tag+'.json'))
    if a.npu:
        if not env.get('ASCEND_RT_VISIBLE_DEVICES','').isdigit():raise ValueError('select one assigned NPU')
        folder('ge','ge')
        folder('build','build')
        folder('tasks','events')
        if a.timing:
            folder('width','width',a.seed)
            folder('rotate','rotation',a.seed)
    else:
        run('reference',root/'answers.json')
        run('program',root/'eager.json')
        for mode in ('sparse','1','4'):folder('xla','j'+mode,mode)
        if a.lower:folder('induct','inductor')
    if a.timing:
        for mode in (['npu']if a.npu else ['cpu','jax']):
            run('measure',root/(mode+'.json'),mode,a.seed,log=mode)
if __name__=='__main__':main()
