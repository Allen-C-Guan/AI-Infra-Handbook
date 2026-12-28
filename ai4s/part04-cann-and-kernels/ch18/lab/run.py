"""One new directory, one declared target. No downloads or automatic selection."""
import os,sys,subprocess,shutil,argparse
from pathlib import Path
def main():
    if not __debug__:raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("--full",action="store_true",help="CPU timing sweep")
    p.add_argument("--cuda-build",action="store_true",help="compile only, needs nvcc and cuobjdump")
    p.add_argument("--npu",action='store_true',help='requires an assigned 950DT')
    p.add_argument("--seed",type=int,default=181)
    p.add_argument("--only",nargs='+',choices=['tiles','npu','pmu','spacing','mix','submit','padding','decision'],help='select NPU experiments')
    a=p.parse_args()
    if a.npu and (a.full or a.cuda_build or not os.getenv("ASCEND_RT_VISIBLE_DEVICES","").isdigit()):p.error("select one assigned NPU and run CPU separately")
    if a.only and not a.npu:p.error("use --only with --npu")
    root=a.directory.resolve();root.mkdir()
    here=Path(__file__).resolve().parent
    env=dict(os.environ,TORCH_DEVICE_BACKEND_AUTOLOAD='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    def call(tag,argv):
        with (root/(tag+'.log')).open('x')as stream:
            subprocess.run(list(map(str,argv)),check=True,env=env,cwd=root,stdout=stream,stderr=subprocess.STDOUT)
        print('done',tag,flush=True)
    def run(tag,file,*args):
        call(tag,[sys.executable,here/(file+'.py'),*args])
    def job(tag,file,*args):
        dst=root/(tag+'-detail')
        run(tag,file,dst,*args)
        shutil.copyfile(dst/'result.json',root/(tag+'.json'))
    if not a.npu:
        run('address','address',root/'address.json')
        if a.full:job('cpu','measure',a.seed)
        else:run('audit','workload',root/'audit.json')
        if a.cuda_build:job('gpu','gpu')
        return
    for task in a.only or ['tiles','npu','pmu','spacing','mix','submit','padding','decision']:
        if task=='tiles':
            call('build',['bash',here/'build.sh',root/'tiles-detail'])
            job('tiles','tiles',a.seed)
        elif task=='pmu':
            job('pmu','counters',a.seed)
            run('join','join',root/'pmu-detail',root/'join.json')
        elif task=='npu':job('npu','measure',a.seed,'--npu')
        else:job(task,task,a.seed)
if __name__=='__main__':main()
