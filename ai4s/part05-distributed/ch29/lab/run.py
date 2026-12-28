"""Start fresh ranks in a new directory for each group of experiments. Run from ch29."""
import argparse,sys,os,hashlib,json,shutil,subprocess
from pathlib import Path
here=Path(__file__).resolve().parent
mpi={'strip':2,'corner':4,'progress':2}
duo=['ten','adjoint','advance','layer','traincheck']
def main():
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--npu',action='store_true')
    p.add_argument('--seed',type=int,default=291)
    p.add_argument('--official',type=Path,help='base directory containing extra and cloud')
    p.add_argument('--only',nargs='+')
    a=p.parse_args()
    if a.npu:
        ids=os.environ.get('ASCEND_RT_VISIBLE_DEVICES','').split(',')
        if len(ids) not in (2,4) or len(ids)!=len(set(ids)) or not all(q.isdigit()for q in ids):
            p.error('select two or four assigned cards')
        if a.official:p.error('official is a CPU experiment')
        tasks=['device_'+z for z in duo]+['timeline']
        if len(ids)==4:tasks.append('device_groups')
    else:
        tasks=list(mpi)+duo+['groups']
        if a.official:tasks.append('official')
    chosen=a.only or tasks
    if set(chosen)-set(tasks) or len(chosen)!=len(set(chosen)):p.error('unavailable or repeated case')
    root=a.out.resolve()
    root.mkdir()
    hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest()for f in sorted(here.glob('*.py'))}
    (root/'scripts.txt').write_text(json.dumps(hashes,indent=1))
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
        TORCH_DEVICE_BACKEND_AUTOLOAD='0',GLOO_SOCKET_IFNAME='lo',WARP_CACHE_PATH=str(root/'warp'),
        PYTHONPYCACHEPREFIX=str(root/'cache'),TORCHINDUCTOR_CACHE_DIR=str(root/'inductor'))
    exe=sys.executable
    for tag in chosen:
        child=env.copy()
        name=tag.removeprefix('device_')
        script=here/(name+'.py')
        out=root/(tag+'.json')
        if name in mpi:
            cmd=[Path(exe).parent/'mpiexec','-n',mpi[name],exe,script,out,a.seed]
        else:
            tmp=root/(tag+'-work')
            n=4 if name=='groups'else 2
            cmd=[exe,script,tmp,a.seed,n]
            if a.npu:
                cmd.append('--npu')
                child['ASCEND_RT_VISIBLE_DEVICES']=','.join(ids[:n])
            if name=='official':
                child['PYTHONPATH']=os.pathsep.join(str(a.official.resolve()/q)for q in ('extra','cloud'))
        with (root/(tag+'.log')).open('x')as f:
            subprocess.run(list(map(str,cmd)),cwd=root,env=child,stdout=f,stderr=subprocess.STDOUT,
                           check=True,timeout=600)
        if name not in mpi:shutil.copyfile(tmp/'result.json',out)
        print('complete',tag,flush=True)

if __name__=='__main__':main()
