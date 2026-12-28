"""Start fresh local workers. Run from ch28. Additional builds use independent optional inputs."""
import sys,os,subprocess,shutil,json,argparse
from pathlib import Path
from sources import sha
folder=Path(__file__).resolve().parent
cpu=dict(lesson='plans',small='exchange',balance='balance',project='project',motion='motion',lease='lease')
card=dict(device_small='exchange',device_balance='balance',device_project='project',device_motion='motion',
          device_lease='lease',device_wide='lease',trace='trace28')
def main():
    if not __debug__:raise RuntimeError('keep assertions enabled')
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    p.add_argument('--npu',action='store_true')
    p.add_argument('--seed',type=int,default=281)
    p.add_argument('--only',nargs='+')
    p.add_argument('--pyg',type=Path,help='directory holding the optional torch-scatter and torch-sparse packages')
    p.add_argument('--model',type=Path,help='directory holding PhysicsNeMo and cloud subdirectories')
    a=p.parse_args()
    root=a.path.resolve()
    if a.npu:
        devices=os.getenv('ASCEND_RT_VISIBLE_DEVICES','').split(',')
        if len(devices)!=2 or len(set(devices))!=2 or not all(v.isdigit()for v in devices):
            p.error('select two different assigned cards')
        if a.pyg or a.model:p.error('use the CPU suite for optional framework probes')
    offered=card.copy()if a.npu else cpu.copy()
    if a.pyg:offered.update(bare='framework',pyg='framework')
    if a.model:offered['model']='framework'
    labels=a.only or list(offered)
    if any(k not in offered for k in labels)or len(set(labels))!=len(labels):p.error('check selected labels')
    root.mkdir()
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',GLOO_SOCKET_IFNAME='lo',
        TORCH_DEVICE_BACKEND_AUTOLOAD='0',WARP_CACHE_PATH=str(root/'warp'),PYTHONPYCACHEPREFIX=str(root/'pycache'))
    hashes={f.name:sha(f.read_bytes())for f in sorted(folder.glob('*.py'))}
    (root/'scripts.txt').write_text(json.dumps(hashes,indent=1))
    for k in labels:
        child=env.copy()
        out=root/(k+'.json');work=root/(k+'-work')
        cmd=[sys.executable,'-u',folder/(offered[k]+'.py')]
        if k=='lesson':cmd.append(out)
        elif k in ('bare','pyg','model'):
            cmd.append(work)
            if k=='pyg':
                child['PYTHONPATH']=str(a.pyg.resolve());cmd.append('--native')
            elif k=='model':
                child['PYTHONPATH']=os.pathsep.join(str(a.model.resolve()/f)for f in ('extra','cloud'))
                cmd.append('--model')
        else:
            cmd.extend([work,a.seed,2])
            if a.npu:cmd.append('--npu')
            if k=='device_wide':cmd.append('--wide')
        with (root/(k+'.log')).open('x')as log:
            subprocess.run(list(map(str,cmd)),cwd=root,env=child,stdout=log,stderr=subprocess.STDOUT,check=True)
        if k!='lesson':shutil.copyfile(work/'result.json',out)
        print(k,'complete',flush=True)
if __name__=='__main__':main()
