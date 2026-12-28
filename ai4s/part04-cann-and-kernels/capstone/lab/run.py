"""Call from volumes/04 in the intact Part IV distribution."""
from pathlib import Path
import argparse,os,sys,subprocess as sp,shutil
here=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError('run with assertions enabled')
p=argparse.ArgumentParser()
p.add_argument('directory',type=Path)
p.add_argument('--seed',type=int,default=411)
p.add_argument('--npu',type=Path,metavar='LOCAL_CH26_BINARY')
opt=p.parse_args()
if opt.npu and not os.getenv('ASCEND_RT_VISIBLE_DEVICES','').isdigit():
    p.error('select one assigned 950DT')
root=opt.directory.resolve()
root.mkdir()
env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
         TORCH_DEVICE_BACKEND_AUTOLOAD='0',PYTHONPYCACHEPREFIX=str(root/'pycache'))
def group(label,fn):
    argv=[sys.executable,'-u',here/(fn+'.py'),root/label,str(opt.seed)]
    if opt.npu:argv.extend([opt.npu.resolve(),'--npu'])
    with (root/(label+'.log')).open('x') as out:
        sp.run(list(map(str,argv)),env=env,cwd=root,stdout=out,stderr=sp.STDOUT,check=True)
    shutil.copyfile(root/label/'result.json',root/(label+'.json'))
    print(label,'ready',flush=True)
if not opt.npu:group('check','check')
group('board' if opt.npu else 'cpu','bench')
group('mobile' if opt.npu else 'host','sessions')
