"""One directory per run. Every experiment gets an independent process."""
from pathlib import Path
import subprocess as sp,sys,os,shutil,argparse
def main():
    if not __debug__:raise RuntimeError('assertions required')
    cpu={'aten':'execution','move_cpu':'address','plan_cpu':'planning','lease_cpu':'lease',
         'select_cpu':'advisor','guard_cpu':'guard','freq_cpu':'frequency'}
    npu={'backend':'backend','race':'league','move_npu':'address','plan_npu':'planning',
         'lease_npu':'lease','select_npu':'advisor','guard_npu':'guard','freq_npu':'frequency'}
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path);p.add_argument('--seed',type=int,default=231)
    p.add_argument('--full',action='store_true')
    p.add_argument('--npu',action='store_true')
    p.add_argument('--cuda-build',action='store_true')
    p.add_argument('--only',nargs='+',choices=list(npu))
    a=p.parse_args()
    if a.npu and (a.full or a.cuda_build or not os.environ.get('ASCEND_RT_VISIBLE_DEVICES','').isdigit()):
        p.error('NPU experiments require one assigned 950DT')
    if a.only and not a.npu:p.error('--only needs --npu')
    root=a.out.resolve();root.mkdir();here=Path(__file__).resolve().parent
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TORCH_DEVICE_BACKEND_AUTOLOAD='0')
    def run(name,script):
        r=root/(name+'-detail');summary=root/(name+'.json')
        cmd=[sys.executable,str(here/(script+'.py'))]
        if script=='lesson':cmd+=[str(summary)]
        else:
            cmd+=[str(r),str(a.seed)]
            if script=='guard':cmd.append(str(root/(name.replace('guard','select')+'.json')))
            if a.npu:cmd+=['--npu']
        with (root/(name+'.log')).open('x')as f:
            sp.run(cmd,cwd=root,check=True,env=env,stdout=f,stderr=sp.STDOUT)
        if script!='lesson':shutil.copyfile(r/'result.json',summary)
        print('done',name,flush=True)
    if a.npu:
        todo=set(a.only or npu)
        if 'guard_npu'in todo:todo.add('select_npu')
        for k,v in npu.items():
            if k in todo:run(k,v)
    else:
        run('lesson','lesson')
        if a.full:
            for k,v in cpu.items():run(k,v)
        if a.cuda_build:run('cuda','vendor')
if __name__=='__main__':main()
