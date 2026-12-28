"""Run from the chapter directory. Each measurement family has a separate process."""
from pathlib import Path
import argparse,os,subprocess as sp,sys,shutil,json

def topology(cpus):
    def siblings(i):
        p=Path(f'/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list')
        return p.read_text().strip() if p.is_file() else None
    return {u:siblings(u)for u in cpus}

def main():
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    for opt in ('full','fftw','cuda-build','npu'):p.add_argument('--'+opt,action='store_true')
    p.add_argument('--seed',type=int,default=221)
    p.add_argument('--cpu-pair',type=int,nargs=2,metavar=('A','B'))
    p.add_argument('--other-pair',type=int,nargs=2,metavar=('A','C'))
    devices=dict(board='route',cache='plans',npu='measure',tasks='layout',match='joint',scale='scale',plane_npu='planes',promote='promote')
    p.add_argument('--only',nargs='+',choices=list(devices))
    a=p.parse_args()
    if a.npu and (a.full or a.fftw or a.cuda_build or not os.environ.get('ASCEND_RT_VISIBLE_DEVICES','').isdigit()):
        p.error('run NPU separately on one assigned 950DT')
    if a.only and not a.npu:p.error('--only requires --npu')
    if (a.cpu_pair or a.other_pair) and not a.fftw:p.error('pairs require --fftw')
    for pair in (a.cpu_pair,a.other_pair):
        if pair and not (len(set(pair))==2 and set(pair)<=os.sched_getaffinity(0)):
            p.error('choose two distinct available logical CPUs')
    root=a.out.resolve();root.mkdir()
    here=Path(__file__).resolve().parent
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TORCH_DEVICE_BACKEND_AUTOLOAD='0')
    def run(tag,program):
        detail=root/(tag+'-detail')
        args=[sys.executable,str(here/(program+'.py'))]
        if program=='lesson':args+=[str(root/'lesson.json')]
        elif program=='vendor':
            args+=[str(detail),'cuda' if tag=='cuda'else 'fftw',str(a.seed)]
            pair=a.cpu_pair if tag=='fftw'else a.other_pair if tag=='split'else None
            if pair:args=['taskset','-c',','.join(map(str,pair)),*args]
        else:args+=[str(detail),str(a.seed)]+(['--npu'] if a.npu else [])
        with (root/(tag+'.log')).open('x')as f:
            sp.run(args,env=env,cwd=root,stdout=f,stderr=sp.STDOUT,check=True)
        if program!='lesson':shutil.copyfile(detail/'result.json',root/(tag+'.json'))
        print('done',tag,flush=True)
    if a.npu:
        for tag in a.only or devices:run(tag,devices[tag])
        return
    run('lesson','lesson')
    if a.fftw:
        ids=sorted(set((a.cpu_pair or sorted(os.sched_getaffinity(0)))+(a.other_pair or [])))
        (root/'siblings.txt').write_text(json.dumps(topology(ids),indent=2))
        run('fftw','vendor')
        if a.other_pair:run('split','vendor')
    if a.cuda_build:run('cuda','vendor')
    if a.full:
        for tag,app in [('host','route'),('cpu','measure'),('places','layout'),('race','joint'),('plane_cpu','planes')]:run(tag,app)
if __name__=='__main__':main()
