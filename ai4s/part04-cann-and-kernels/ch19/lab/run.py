"""One fresh directory. Install dependencies independently. No downloads or automatic device selection."""
import argparse,os,sys,subprocess,shutil
from pathlib import Path
def main():
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--seed',type=int,default=191)
    p.add_argument('--full',action='store_true',help='include the CPU sweep')
    p.add_argument('--npu',action='store_true')
    targets=['device','trace','npu','factor','gate','columns','life','packet']
    p.add_argument('--only',nargs='+',choices=targets)
    a=p.parse_args()
    if a.npu and (a.full or not os.getenv('ASCEND_RT_VISIBLE_DEVICES','').isdigit()):
        p.error('choose a single assigned 950DT and run CPU separately')
    if a.only and not a.npu:p.error('use --only with --npu')
    root=a.folder.resolve();root.mkdir()
    here=Path(__file__).resolve().parent
    env=dict(os.environ,TORCH_DEVICE_BACKEND_AUTOLOAD='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    def call(name,cmd):
        log=root/(name+'.log')
        with log.open('x')as f:
            subprocess.run(list(map(str,cmd)),check=True,cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT)
        print('done',name,flush=True)
    def job(name,file,folder=None):
        d=folder or root/(name+'-detail')
        call(name,[sys.executable,here/(file+'.py'),d,a.seed]+(['--npu'] if a.npu else []))
        shutil.copyfile(d/(('trace' if name=='trace'else file)+'.json'),root/(name+'.json'))
    if not a.npu:
        call('lesson',[sys.executable,here/'lesson.py',root/'lesson.json'])
        job('host','route')
        if a.full:job('cpu','sweep')
    else:
        for name in a.only or targets:
            if name=='packet':
                d=root/'packet-detail'
                call('build',['bash',here/'build.sh',d])
                job(name,name,d);job('replicas','replicas',d)
            elif name=='device':
                job(name,'route')
                lines=[l[l.index('VariableFallbackKernel.cpp'):]for l in (root/'device.log').read_text(errors='replace').splitlines()
                       if 'VariableFallbackKernel.cpp'in l and 'scatter_add.out'in l]
                (root/'stderr.txt').write_text(''.join(l+'\n'for l in lines))
            else:job(name,dict(npu='sweep',life='lifetime',trace='engine',factor='factor',gate='gate',columns='columns')[name])
if __name__=='__main__':main()
