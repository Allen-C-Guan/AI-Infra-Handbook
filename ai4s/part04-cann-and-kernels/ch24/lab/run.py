"""Run from ch24 in a fresh directory. Keep MACE and e3nn 0.5.8 in separate processes."""
from pathlib import Path
import sys,os,shutil,argparse,subprocess as sp
def main():
    if not __debug__:raise RuntimeError('assertions required')
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path);p.add_argument('--seed',type=int,default=241)
    p.add_argument('--full',action='store_true')
    p.add_argument('--frontend',type=Path,help='package root for cuequivariance-torch on CPU')
    p.add_argument('--mace',type=Path,help='separate target with e3nn 0.4.4, mace and its dependencies')
    p.add_argument('--npu',action='store_true')
    p.add_argument('--cuda',action='store_true')
    p.add_argument('--compile-only',action='store_true')
    p.add_argument('--binary',type=Path,help='trust only a locally built program directory')
    board={'kernel':'kernel','board':'steps','place_npu':'layout','fusion':'fusion','consumers':'consumers','curvature':'curvature'}
    p.add_argument('--only',nargs='+',choices=list(board))
    a=p.parse_args()
    if (a.binary or a.only)and not a.npu:p.error('--binary and --only require --npu')
    if a.npu and not os.environ.get('ASCEND_RT_VISIBLE_DEVICES','').isdigit():p.error('one assigned 950DT required')
    if sum(map(bool,(a.cuda,a.npu,a.compile_only)))>1:p.error('run targets separately')
    if (a.cuda or a.npu or a.compile_only)and (a.full or a.frontend or a.mace):p.error('use separate CPU processes')
    if a.mace and not a.frontend:p.error('MACE test also needs --frontend')
    root=a.out.resolve();root.mkdir()
    here=Path(__file__).resolve().parent
    base=dict(os.environ,TORCH_DEVICE_BACKEND_AUTOLOAD='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    def invoke(tag,args,env):
        with (root/(tag+'.log')).open('x')as f:
            sp.run([sys.executable,*map(str,args)],cwd=root,stdout=f,stderr=sp.STDOUT,check=True,env=env)
        print('done',tag,flush=True)
    def item(tag,app,args=(),env=base):
        target=root/(tag+'-detail')
        invoke(tag,[here/(app+'.py'),target,a.seed,*args],env)
        shutil.copyfile(target/'result.json',root/(tag+'.json'))
    if a.npu or a.compile_only:
        todo=set(a.only or board)
        binary=a.binary.resolve()if a.binary else root/'generated'
        if not a.binary and (todo-{'place_npu'} or a.compile_only):
            invoke('compile',[here/'combine.py',binary],base)
        if a.compile_only:return
        for name,app in board.items():
            if name in todo:item(name,app,[binary,'--npu']if name!='place_npu'else ['--npu'])
        return
    if a.cuda:
        item('cuda','public',['--cuda'])
        return
    for tag in ('lesson','field'):
        invoke(tag,[here/(tag+'.py'),root/(tag+'.json')],base)
    if a.full:
        item('host','steps');item('place_cpu','layout')
    if a.frontend:
        frontend=str(a.frontend.resolve())
        item('public_cpu','public',env=dict(base,PYTHONPATH=frontend))
        if a.mace:
            env=dict(base,PYTHONPATH=os.pathsep.join((str(a.mace.resolve()),frontend)),MPLCONFIGDIR=str(root/'mpl'))
            item('mace_cpu','macecase',env=env)
if __name__=='__main__':main()
