"""Execute the selected suite from ch27 using a new directory. Each case starts a new group."""
import os,sys,subprocess as sp,json,shutil,hashlib,argparse
from pathlib import Path
lab=Path(__file__).resolve().parent
groups={
    'paper':('ownership',0),'placements':('layout',2),'uneven':('vary',2),'graph':('irregular',2),
    'slabs':('field',2),'cache':('geometry',2),'mesh':('groups',4),
    'shard':('domain',2),'library':('irregular',2),
    'device_placements':('layout',2),'device_uneven':('vary',2),'device_graph':('irregular',2),
    'device_cache':('geometry',2),'device_slabs':('field',2),'device_mesh':('groups',4),
    'device_trace':('events',2)}
def main():
    if not __debug__:raise RuntimeError('keep assertions enabled')
    p=argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    p.add_argument('--seed',default=271,type=int)
    p.add_argument('--npu',action='store_true')
    p.add_argument('--physics',type=Path,help='root containing extra and cloud dependency directories')
    p.add_argument('--only',nargs='+',choices=groups)
    a=p.parse_args()
    allowed=[k for k in groups if k.startswith('device_')==a.npu and (a.physics or k not in ('library','shard'))]
    g=sorted(os.sched_getaffinity(0))
    if a.npu:
        cards=os.getenv('ASCEND_RT_VISIBLE_DEVICES','').split(',')
        if len(cards)not in (2,4)or len(set(cards))!=len(cards)or not all(i.isdigit()for i in cards):
            p.error('select two or four assigned devices, comma separated')
        if len(cards)==2:allowed.remove('device_mesh')
    picks=a.only or allowed
    if any(k not in allowed or groups[k][1]>len(g)for k in picks)or len(set(picks))!=len(picks):
        p.error('incompatible group selection, process count, or setup')
    out=a.dest.resolve()
    out.mkdir()
    env=dict(os.environ,TORCH_DEVICE_BACKEND_AUTOLOAD='0',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
             OPENBLAS_NUM_THREADS='1',GLOO_SOCKET_IFNAME='lo',PYTHONPYCACHEPREFIX=str(out/'pycache'),
             WARP_CACHE_PATH=str(out/'warp'))
    versions={f.name:hashlib.sha256(f.read_bytes()).hexdigest()for f in sorted(lab.glob('*.py'))}
    (out/'scripts.txt').write_text(json.dumps(versions,indent=1))
    for name in picks:
        script,n=groups[name]
        dest=out/(name+'-work')
        target=out/(name+'.json')
        cmd=[sys.executable,'-u',lab/(script+'.py'),dest if n else target]
        if n:cmd.extend([a.seed,n])
        here=env.copy()
        if a.npu:
            here['ASCEND_RT_VISIBLE_DEVICES']=','.join(cards[:n])
            cmd.append('--npu')
        if name in ('library','shard') or (a.physics and name=='device_graph'):
            root=a.physics.resolve()
            dirs=[root/'extra',root/'cloud']
            if not all(d.is_dir()for d in dirs):raise ValueError('missing pinned optional environment')
            here['PYTHONPATH']=os.pathsep.join(list(map(str,dirs))+([here['PYTHONPATH']]if here.get('PYTHONPATH')else[]))
            if script=='irregular':cmd.append('--library')
        with (out/(name+'.log')).open('x')as log:
            sp.run(list(map(str,cmd)),env=here,cwd=out,stdout=log,stderr=sp.STDOUT,check=True)
        if n:shutil.copyfile(dest/'result.json',target)
        print(name,'done',flush=True)
if __name__=='__main__':main()
