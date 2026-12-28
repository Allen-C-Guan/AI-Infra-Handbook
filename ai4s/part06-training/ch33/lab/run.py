"""Each output tree is immutable after completion. Use another directory to repeat."""
from pathlib import Path
import os,sys,argparse,hashlib,json,subprocess
root=Path(__file__).resolve().parent
def scripts():
    return {f.name:hashlib.sha256(f.read_bytes()).hexdigest()for f in sorted(root.iterdir())if f.suffix in ('.py','.txt')}
def main():
    if not __debug__:raise RuntimeError('keep assertions enabled')
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--seed',type=int,default=331)
    p.add_argument('--npu',action='store_true')
    p.add_argument('--inductor',action='store_true')
    p.add_argument('--only',nargs='+')
    args=p.parse_args()
    if args.npu:
        ids=os.environ.get('ASCEND_RT_VISIBLE_DEVICES','').split(',')
        if len(ids)!=2 or len(set(ids))!=2 or not all(k.isdigit() for k in ids):p.error('two assigned cards required')
    out=args.out.resolve()
    labels=['device']if args.npu else ['objective','plans','samplers','single','shapes','cpu','uneven']
    if args.inductor:
        if args.npu:p.error('compiler test is a separate CPU trial')
        labels+=['inductor']
    jobs=args.only or labels
    if len(set(jobs))!=len(jobs)or set(jobs)-set(labels):p.error('unknown job or repeated name')
    out.mkdir()
    env=dict(os.environ,TORCH_DEVICE_BACKEND_AUTOLOAD='0',GLOO_SOCKET_IFNAME='lo',
             OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             TORCH_DISTRIBUTED_DEBUG='OFF',PYTHONPYCACHEPREFIX=str(out/'cache'),
             TORCHINDUCTOR_COMPILE_THREADS='1',TORCHINDUCTOR_CACHE_DIR=str(out/'inductor-cache'))
    meta=dict(seed=args.seed,torch_files=scripts(),cpus=sorted(os.sched_getaffinity(0)),
              npu=args.npu,port=env.get('HCCL_NPU_SOCKET_PORT_RANGE'))
    (out/'programs.txt').write_text(json.dumps(meta,indent=1))
    if args.npu:
        with (out/'topology.txt').open('x')as f:
            subprocess.run(['npu-smi','info','-t','topo'],stdout=f,check=True,timeout=30)
    for k in jobs:
        target=out/(k+'.json')
        wd=out/(k+'-work')
        file={'device':'suite','cpu':'suite','single':'pairwise','inductor':'shapes'}.get(k,k)
        params=[args.seed,target]
        if k in ('device','cpu','uneven'):params=[wd,args.seed,2]+(['--npu'] if args.npu else [])
        if k=='objective':params=[target]
        if k=='single':params=['single',*params]
        if k=='inductor':params.append('--inductor')
        cmd=[sys.executable,root/(file+'.py'),*params]
        with (out/(k+'.log')).open('x')as log:
            subprocess.run(['timeout','--kill-after=8s','700s',*map(str,cmd)],stdout=log,stderr=subprocess.STDOUT,env=env,cwd=out,check=True)
        if wd.is_dir():
            data=json.loads((wd/'result.json').read_text())
            if k=='uneven':target.write_text(json.dumps(data,separators=(',',':')))
            else:
                for lab in ('gradient','watch','messages','pairwise'):
                    rows=[dict(rank=q['rank'],environment=q['environment'],**q[lab])for q in data['ranks']]
                    name=('device_' if k=='device' else '')+lab+'.json'
                    (out/name).write_text(json.dumps(dict(seed=args.seed,n=2,ranks=rows),separators=(',',':')))
        print(k,'complete',flush=True)
if __name__=='__main__':main()
