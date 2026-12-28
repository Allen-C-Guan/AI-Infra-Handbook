"""Fresh processes for the reference, framework routes, and timing study."""
import os,sys,subprocess,argparse
from pathlib import Path
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('dest',type=Path)
    parser.add_argument('--dgl-python',type=Path,help='path to the DGL 1.1.3 environment Python binary')
    parser.add_argument('--seed',type=int,default=2909)
    args=parser.parse_args()
    if not __debug__:raise RuntimeError('enable assertions')
    env=dict(os.environ,DGLBACKEND='pytorch',TORCH_DEVICE_BACKEND_AUTOLOAD='0',
             OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    env.pop('PYTHONPATH',None)
    folder=args.dest.resolve();folder.mkdir()
    def run(script,*vals,py=sys.executable):
        subprocess.run([str(py),Path(__file__).with_name(script+'.py'),*map(str,vals)],env=env,check=True)
    for file,label in [('edges','edges'),('pyroute','pyg'),('sampled','sampled'),('nonlinear','nonlinear'),
                       ('pressure','pressure'),('handoff','export')]:run(file,folder/(label+'.json'))
    if args.dgl_python:
        run('dgroute',folder/'dgl.json',py=args.dgl_python)
    run('device','cpu',folder/'device')
    run('compare',folder/'compare.json',args.seed)
    print('CPU replay complete',folder)
if __name__=='__main__':main()
