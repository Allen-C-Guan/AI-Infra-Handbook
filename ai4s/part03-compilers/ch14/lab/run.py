"""Create a fresh CPU or NPU bundle. Never load or run code from a JSON artifact."""
from pathlib import Path
import os,sys,argparse,subprocess,shutil
def main():
    if not __debug__:raise RuntimeError("Python assertions required")
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--lower',action='store_true')
    p.add_argument('--timing',action='store_true')
    p.add_argument('--npu',action='store_true',help='separate run with one assigned and explicitly visible NPU')
    p.add_argument('--seed',type=int,default=1414)
    args=p.parse_args()
    root=args.folder.resolve()
    root.mkdir()
    env=dict(os.environ,TORCH_DEVICE_BACKEND_AUTOLOAD='0',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',TORCHINDUCTOR_FX_GRAPH_CACHE='0',TORCHINDUCTOR_COMPILE_THREADS='1',
        TORCHINDUCTOR_CACHE_DIR=str(root/'cache'))
    env.pop('TORCH_LOGS',None)
    def run(file,*arguments):
        with (root/(file+'.log')).open('x')as log:
            subprocess.run([sys.executable,str(Path(__file__).with_name(file+'.py')),*map(str,arguments)],
                env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        print('finished',file,flush=True)
    if args.npu:
        if not env.get('ASCEND_RT_VISIBLE_DEVICES','').isdigit():raise ValueError("select one assigned device")
        run('air14',root/'ge')
        shutil.copyfile(root/'ge/all.json',root/'air.json')
        run('extension',root/'fixed.json')
        run('science_device',root/'science.json')
        run('isolate',root/'isolate.json')
        run('seed',root/'seed')
        shutil.copyfile(root/'seed/result.json',root/'seed.json')
        run('trace14',root/'profile')
        run('extract',root/'profile',root/'tasks.json')
        if args.timing:run('device_clock',root/'device.json',args.seed)
        return
    for k in ('split','cost','decompose','version','hooks'):run(k,root/(k+'.json'))
    lower=['--lower']if args.lower else []
    run('higher',root/'higher.json',*lower)
    if args.lower:
        for k in ('lower','remat'):
            run(k,root/k)
            shutil.copyfile(root/k/'result.json',root/(k+'.json'))
    if args.timing:
        run('budget',root/'timed',args.seed,*lower)
        shutil.copyfile(root/'timed/result.json',root/'budget.json')
if __name__=='__main__':main()
