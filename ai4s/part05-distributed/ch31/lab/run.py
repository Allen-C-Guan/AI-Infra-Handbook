"""Each case runs in separate workers with its own file store, affinity and output directory."""
import sys,subprocess,hashlib,json,os,argparse,shutil
from pathlib import Path
labs=['letters','layout','moves','domains','grid','backward','window','drift']
base=['contract','packet','check','separate','timeout']+labs
cards=['device_'+v for v in labs]+['capture']
folder=Path(__file__).resolve().parent

def main():
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('--seed',type=int,default=311)
    p.add_argument('--npu',action='store_true')
    p.add_argument('--only',nargs='+')
    args=p.parse_args()
    names=cards if args.npu else base
    selected=args.only or names
    if len(selected)!=len(set(selected))or set(selected)-set(names):p.error('unknown or repeated experiment')
    root=args.output.resolve()
    if args.npu:
        ids=os.getenv('ASCEND_RT_VISIBLE_DEVICES','').split(',')
        if len(set(ids))!=4 or len(ids)!=4 or not all(x.isdigit()for x in ids):p.error('four assigned cards are required')
    root.mkdir()
    sums={f.name:hashlib.sha256(f.read_bytes()).hexdigest()for f in sorted(folder.iterdir())if f.suffix in ('.py','.txt')}
    (root/'hashes.txt').write_text(json.dumps(sums,indent=1))
    if args.npu:
        with (root/'topology.txt').open('x')as stream:
            subprocess.run(['npu-smi','info','-t','topo'],stdout=stream,check=True,timeout=30)
    exe=sys.executable
    for job in selected:
        env=dict(os.environ,TORCH_DEVICE_BACKEND_AUTOLOAD='0',GLOO_SOCKET_IFNAME='lo',
            OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',
            TORCH_DISTRIBUTED_DEBUG='DETAIL'if job in ('check','separate')else 'OFF',
            PYTHONPYCACHEPREFIX=str(root/'cache'),PATH=str(Path(exe).parent)+os.pathsep+os.environ['PATH'])
        out=root/(job+'.json')
        work=root/(job+'-work')
        if job=='contract':cmd=[exe,folder/'contract.py',out]
        elif job=='packet':cmd=[Path(exe).parent/'mpiexec','-n',4,exe,folder/'packet.py',out]
        else:
            test=job in ('check','separate','timeout')
            script='diagnose'if test else job.removeprefix('device_')
            cmd=[exe,folder/(script+'.py'),work,args.seed,4]
            if test:
                cmd+=['short']
                if job!='check':cmd+=['isolate'if job=='separate'else 'delay']
            if args.npu:cmd+=['--npu']
        with (root/(job+'.log')).open('x')as log:
            wait=40 if job in ('check','separate','timeout')else 600
            subprocess.run(['timeout','--kill-after=6s',str(wait)+'s',*map(str,cmd)],stdout=log,stderr=subprocess.STDOUT,
                           cwd=root,env=env,check=True)
        if job not in ('contract','packet'):shutil.copyfile(work/'result.json',out)
        print(job,'complete',flush=True)
if __name__=='__main__':main()
