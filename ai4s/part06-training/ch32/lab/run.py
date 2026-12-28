"""No dataset download or global cache flush. Work only under a new directory."""
import os,hashlib,sys,subprocess,argparse,json
from pathlib import Path
base=Path(__file__).resolve().parent
def hashes():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest()for p in sorted(base.iterdir())
            if p.suffix=='.py' or p.name in ('air.json','requirements.txt')}
def main():
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path);p.add_argument('--seed',type=int,default=321)
    p.add_argument('--device',choices=['cpu','cuda','npu'],default='cpu')
    p.add_argument('--only',nargs='+')
    args=p.parse_args()
    if args.device=='npu'and not os.getenv('ASCEND_RT_VISIBLE_DEVICES','').isdigit():p.error('assign one physical NPU')
    if args.device=='cuda'and not os.getenv('CUDA_VISIBLE_DEVICES','').isdigit():p.error('assign one physical GPU')
    root=args.output.resolve()
    pool=os.sched_getaffinity(0)
    if len(pool)<5:p.error('keep at least five CPUs available')
    names=['field','blocks','orders','pipeline','resume','cost']if args.device=='cpu'else ['handoff']+(['spotlight']if args.device=='npu'else [])
    jobs=args.only or names
    if set(jobs)-set(names)or len(set(jobs))!=len(jobs):p.error('invalid experiment selection')
    jobs=[k for k in names if k in jobs]
    root.mkdir()
    meta=dict(script=hashes(),seed=args.seed,device=args.device,cpus=sorted(pool),python=sys.version,
         visible=os.getenv('ASCEND_RT_VISIBLE_DEVICES' if args.device=='npu'else 'CUDA_VISIBLE_DEVICES') if args.device!='cpu'else None)
    (root/'programs.txt').write_text(json.dumps(meta,indent=1))
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             TORCH_DEVICE_BACKEND_AUTOLOAD='0',PYTHONPYCACHEPREFIX=str(root/'pycache'))
    folder=root/'data'
    if 'blocks' not in jobs and any(k not in ('field','spotlight')for k in jobs):
        from blocks import create
        create(folder)
    for k in jobs:
        target=root/(k+'.json')
        inputs=[folder,args.seed,target]
        if k=='field':inputs=[target]
        if k=='blocks':inputs=[folder,target]
        if k=='handoff':inputs.append(args.device)
        if k=='spotlight':inputs[0]=root/'profiles'
        cmd=[sys.executable,base/(k+'.py'),*inputs]
        with (root/(k+'.log')).open('x')as out:
            subprocess.run(['timeout','--kill-after=8s','600s',*map(str,cmd)],check=True,
                           cwd=root,env=env,stdout=out,stderr=subprocess.STDOUT)
        print(k,'complete',flush=True)
if __name__=='__main__':main()
