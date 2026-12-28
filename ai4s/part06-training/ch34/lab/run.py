"""Local, pair and four-rank evidence. Never load a checkpoint supplied by a third party."""
from pathlib import Path
from hashlib import sha256
import json,sys,os,subprocess,argparse
base=Path(__file__).resolve().parent
def hashed(path):return sha256(path.read_bytes()).hexdigest()
def hashes():
    return {p.name:hashed(p)for p in sorted(base.iterdir())if p.suffix in ('.py','.txt')}
def main():
    if not __debug__:raise RuntimeError('assertions must remain enabled')
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--seed',type=int,default=341)
    parser.add_argument('--mode',choices=['host','device','grid'],default='host')
    parser.add_argument('--only',nargs='+')
    a=parser.parse_args()
    host=a.mode=='host'
    names={'host':['local','pair','grid','write','read','one'],'device':['local','pair','write','read'],'grid':['grid']}[a.mode]
    if a.only:
        if set(a.only)-set(names):parser.error('invalid test selection')
        names=[k for k in names if k in a.only or k=='write'and set(a.only)&{'read','one'}]
    if not host:
        ids=os.getenv('ASCEND_RT_VISIBLE_DEVICES','').split(',')
        if not all(v.isdigit() for v in ids) or len(ids)!=len(set(ids)) or len(ids)!=(4 if a.mode=='grid'else 2):
            parser.error('assign the appropriate number of devices')
    d=a.output.resolve();d.mkdir()
    def write(name,data):
        with (d/name).open('x')as f:json.dump(data,f,separators=(',',':'),allow_nan=False)
    write('programs.txt',dict(mode=a.mode,seed=a.seed,versions=hashes(),cpus=sorted(os.sched_getaffinity(0)),
        ports=None if host else os.getenv('HCCL_NPU_SOCKET_PORT_RANGE')))
    if not host:
        with (d/'topology.txt').open('x')as f:subprocess.run(['npu-smi','info','-t','topo'],check=True,timeout=30,stdout=f)
    folder=d/'checkpoint'
    for job in names:
        use=not host and job!='write'
        prefix='device_'if use else ''
        env=dict(os.environ,PYTHONPYCACHEPREFIX=str(d/'cache'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
            TORCH_DEVICE_BACKEND_AUTOLOAD='0',MKL_NUM_THREADS='1',GLOO_SOCKET_IFNAME='lo',TORCH_DISTRIBUTED_DEBUG='OFF')
        work=d/(job+'-work')
        params=[work,a.seed,4 if job=='grid'else 2]
        source='session'
        if job=='grid':source='hybrid'
        if job in ('write','read','one'):
            source='restore'
            params.extend([job,folder])
            if job=='one':params=['one',folder,d/'one.json']
        if job=='local':params=['local',d/'local.txt',a.seed]
        if use:params.append('--npu')
        cmd=[sys.executable,base/(source+'.py'),*params]
        with (d/(job+'.log')).open('x')as f:
            subprocess.run(['timeout','--kill-after=12s','750s',*map(str,cmd)],check=True,cwd=d,
                           stdout=f,stderr=subprocess.STDOUT,env=env)
        if job=='local':
            v=json.loads((d/'local.txt').read_text())
            for key in ['ledger','loadstate','activations']:
                write(prefix+key+'.json',dict(seed=a.seed,meta=v['meta'],data=v[key]))
        elif job!='one':
            obj=json.loads((work/'result.json').read_text())
            if job=='pair':
                for tag in ['groups','shard']+(['intervals']if use else []):
                    write(prefix+tag+'.json',dict(seed=a.seed,n=2,ranks=[
                         dict(rank=r['rank'],environment=r['environment'],**r[tag])for r in obj['ranks']]))
            else:write(('source_' if job=='write' and not host else prefix)+job+'.json',obj)
        if job=='write':
            write('stored.txt',{p.name:hashed(p)for p in folder.iterdir() if p.is_file()})
        print(a.mode,job,'complete',flush=True)
if __name__=='__main__':main()
