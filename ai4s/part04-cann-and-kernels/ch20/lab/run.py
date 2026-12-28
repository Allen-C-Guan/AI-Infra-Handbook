"""New output directory per trial. No automatic downloads, device selection or installation."""
import sys,os,subprocess,shutil,argparse
from pathlib import Path
def main():
    if not __debug__:raise RuntimeError('assertions required')
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--seed',type=int,default=201)
    p.add_argument('--full',action='store_true',help='run CPU clocks and training')
    p.add_argument('--cuda-build',action='store_true',help='SM90 offline build only')
    p.add_argument('--npu',action='store_true')
    names=['order','device','npu','isolate','incoming','decide','rounds','refresh']
    p.add_argument('--only',nargs='+',choices=names)
    a=p.parse_args()
    if a.npu and (a.full or a.cuda_build or not os.getenv('ASCEND_RT_VISIBLE_DEVICES','').isdigit()):
        p.error('select one assigned 950DT, run CPU separately')
    if a.only and not a.npu:p.error('use --only with --npu')
    root=a.folder.resolve();root.mkdir()
    here=Path(__file__).resolve().parent
    env=dict(os.environ,TORCH_DEVICE_BACKEND_AUTOLOAD='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    if a.npu:env['TASK_QUEUE_ENABLE']='1'
    def call(name,cmd):
        with (root/(name+'.log')).open('x')as log:
            subprocess.run(list(map(str,cmd)),cwd=root,stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
        print('done',name,flush=True)
    def job(name,file,args):
        call(name,[sys.executable,here/(file+'.py'),*args])
        shutil.copyfile(Path(args[0])/(file+'.json'),root/(name+'.json'))
    if not a.npu:
        call('lesson',[sys.executable,here/'lesson.py',root/'lesson.json'])
        if a.cuda_build:job('gpu','gpu',[root/'sm90'])
        if a.full:job('cpu','bench',[root/'cpu-detail',a.seed])
        return
    build=root/'bin'
    call('build',['bash',here/'build.sh',build])
    for name in a.only or names:
        if name in ('order','device'):job(name,name,[build,a.seed])
        else:job(name,'bench'if name=='npu'else name,[root/(name+'-detail'),a.seed,build])
        if name=='npu':
            lines=[v[v.index("VariableFallbackKernel.cpp"):]for v in (root/'npu.log').read_text(errors='replace').splitlines()
                if "VariableFallbackKernel.cpp" in v and "will fall back to run on the CPU" in v and "segment_reduce" in v]
            (root/'stderr.txt').write_text(''.join(v+'\n'for v in lines))
if __name__=='__main__':main()
