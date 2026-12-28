"""Isolated reader runner. Never reuse a previous output directory."""
from pathlib import Path
import sys,subprocess,argparse,os,shutil
def main():
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--lower',action='store_true')
    p.add_argument('--timing',action='store_true')
    p.add_argument('--seed',type=int,default=1378)
    args=p.parse_args()
    d=args.folder.resolve();d.mkdir()
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
        TORCH_DEVICE_BACKEND_AUTOLOAD='0',TORCHINDUCTOR_FX_GRAPH_CACHE='0',TORCHINDUCTOR_COMPILE_THREADS='1',
        TORCHINDUCTOR_CACHE_DIR=str(d/'cache'))
    for key in ('TORCH_LOGS','TORCHDYNAMO_CAPTURE_SCALAR_OUTPUTS','TORCHDYNAMO_CAPTURE_DYNAMIC_OUTPUT_SHAPE_OPS'):
        env.pop(key,None)
    def run(name,key,*argv):
        cmd=[sys.executable,str(Path(__file__).with_name(name+'.py')),*map(str,argv)]
        with (d/(key+'.process.log')).open('x')as f:subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        print('completed',key,flush=True)
    for name,k in [('sample','sample'),('diagnose','logs'),('context13','context'),
                   ('audit_inputs','boundary'),('workload','job')]:
        run(name,k,d/(k+'.json'))
    for mode in ['eager','capture','extra']+(['inductor']if args.lower else []):
        run('capture',mode,d/(mode+'.json'),mode)
        if mode!='extra':
            run('test_routes','repair-'+mode,d/('repair-'+mode+'.json'),mode)
    if args.lower:
        run('lower','lower',d/'programs')
        shutil.copyfile(d/'programs/result.json',d/'lower.json')
        run('points','points',d/'points.json')
        run('isolate','empty',d/'isolation','--lower')
        shutil.copyfile(d/'isolation/result.json',d/'empty.json')
    if args.timing:
        run('measure','clock',d/'timed',args.seed)
        shutil.copyfile(d/'timed/result.json',d/'clock.json')
    run('ticket','ticket',d,d/'ticket.json')
if __name__=='__main__':main()
