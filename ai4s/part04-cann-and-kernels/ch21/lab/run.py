"""Chapter 21 independent outputs. Extensions are initialized only in their own processes."""
from pathlib import Path
import sys,os,shutil,argparse,subprocess
def main():
    if not __debug__:raise RuntimeError('assertions required')
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--seed',type=int,default=211)
    p.add_argument('--full',action='store_true')
    p.add_argument('--cuda-build',action='store_true')
    p.add_argument('--npu',action='store_true')
    p.add_argument('--extensions',type=Path,help='new directory created by rebuild.sh, containing gnn and deps')
    devices=['native','gnn','adapter','prices_gnn','prices_adapter','boardplan','reuse','life_ad','contest','width','joint']
    p.add_argument('--only',nargs='+',choices=devices)
    a=p.parse_args()
    if a.npu and (a.full or a.cuda_build or not os.getenv('ASCEND_RT_VISIBLE_DEVICES','').isdigit()):
        p.error('one assigned 950DT, separate from CPU')
    if (a.only or a.extensions) and not a.npu:p.error('use --npu')
    root=a.folder.resolve();root.mkdir()
    here=Path(__file__).resolve().parent
    env=dict(os.environ,TORCH_DEVICE_BACKEND_AUTOLOAD='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    if a.npu:
        env.update(CANN_TARGET='950')
        if a.extensions:
            d=a.extensions.resolve()
            env['PYTHONPATH']=os.pathsep.join([str(d/'gnn/python'),str(d/'deps'),env.get('PYTHONPATH','')])
    def execute(name,script,params):
        with (root/(name+'.log')).open('x')as f:
            subprocess.run([sys.executable,str(here/(script+'.py')),*map(str,params)],env=env,
                           stdout=f,stderr=subprocess.STDOUT,cwd=root,check=True)
        print('done',name,flush=True)
    def task(name,script,*args):
        u=root/(name+'-detail')
        execute(name,script,[u,*args])
        shutil.copyfile(u/(script+'.json'),root/(name+'.json'))
    if not a.npu:
        execute('lesson','lesson',[root/'lesson.json'])
        if a.cuda_build:task('cuda','cuda')
        if a.full:
            task('host','host',a.seed)
            task('calls','sequence',a.seed,'csr')
            task('life','lifetime',a.seed,'csr')
            task('cpuplan','builder',a.seed)
        return
    for k in a.only or devices:
        if k in ['native','gnn','adapter']:task(k,'routes',a.seed,k)
        elif k.startswith('prices_'):task(k,'sequence',a.seed,k[7:])
        elif k=='boardplan':task(k,'builder',a.seed,'--npu')
        elif k=='life_ad':task(k,'lifetime',a.seed,'adapter')
        else:task(k,k,a.seed)
if __name__=='__main__':main()
