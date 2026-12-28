"""Create a separate CPU or NPU experiment directory. Dataset path optional, no automatic network access."""
from pathlib import Path
import argparse,sys,os,subprocess,shutil,json
def main():
    if not __debug__:raise RuntimeError('keep assertions on')
    p=argparse.ArgumentParser()
    p.add_argument('directory',type=Path)
    p.add_argument('--data',type=Path,help='path to the verified cylinder_flow validation file')
    p.add_argument('--npu',action='store_true')
    p.add_argument('--kernel-cache',action='store_true',help='optional NPU intervention with two fresh directories')
    p.add_argument('--lower',action='store_true',help='build CPU programs with Inductor and look at cross-process caches')
    p.add_argument('--timing',action='store_true',help='run short and full distribution timing policies')
    p.add_argument('--blocks',type=int,default=60,help='number of extra blocks of 3500 CPU calls, use 0 to skip')
    p.add_argument('--seed',type=int,default=159)
    a=p.parse_args()
    root=a.directory.resolve();root.mkdir()
    env=dict(os.environ,TORCH_DEVICE_BACKEND_AUTOLOAD='0',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
          TORCHINDUCTOR_FX_GRAPH_CACHE='0',TORCHINDUCTOR_COMPILE_THREADS='1',TORCHINDUCTOR_CACHE_DIR=str(root/'cache'))
    for key in ('TORCH_LOGS','TORCHINDUCTOR_AUTOGRAD_CACHE'):env.pop(key,None)
    def run(name,*args,log=None):
        with (root/((log or name)+'.log')).open('x')as f:
            subprocess.run([sys.executable,str(Path(__file__).with_name(name+'.py')),*map(str,args)],
                env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        print('finished',log or name,flush=True)
    def run_folder(name,tag,*args):
        d=root/(tag+'-detail')
        run(name,data,d,*args,log=tag)
        shutil.copyfile(d/'result.json',root/(tag+'.json'))
    data=root/'data'
    run('specimen',data,*([a.data.resolve()]if a.data else []))
    if a.npu:
        if not env.get('ASCEND_RT_VISIBLE_DEVICES','').isdigit():raise ValueError('select one assigned NPU')
        run_folder('device','ge')
        if a.kernel_cache:run_folder('kernel_cache','kernel')
        run('grad_device',data,root/'devicegrad.json')
    else:
        for name,tag in [('ownership','owner'),('change','change'),('observe','capture'),('logs','logs'),('pressure','pressure')]:
            run(name,data,root/(tag+'.json'))
        for tag in ('bucket','route'):
            run(tag,data,root/(tag+'.json'),*(['--lower']if a.lower else []))
        if a.lower:
            run_folder('native','native')
            run_folder('persist','persist')
    if a.timing:
        for kind,tag in ([('npu','npu'),('npu-order','longtail')]if a.npu else [('cpu','cpu'),('order','order')]):
            run_folder('series',tag,a.seed,kind,a.blocks if kind=='cpu'else 0)
        if a.npu:run('prerun',root/'longtail-detail/cycle_static.log',root/'prerun.json')
        run('ledger',root,root/'ledger.json')
if __name__=='__main__':main()
