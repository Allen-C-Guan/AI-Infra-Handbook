"""Start in ch26. Every group uses its own Python process; failure logs stay under OUT."""
import argparse,subprocess as sp,os,sys,shutil
from pathlib import Path
base=dict(schedule='plan',host_exam='exam',choice='decisions',host='baseline')
board=dict(inventory='inventory',direct='direct',board_exam='exam',board='baseline',
           trials='trials',metrics='metrics',reverse='fan',streams='streams',retire='retire',
           replay='replay',arrival='arrival',step='step',accuracy='accuracy',graphs='graphs',
           inside='inside',ge_call='ge_call',industry='industry')
def main():
    if not __debug__:raise RuntimeError('assertions required')
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--seed',type=int,default=261)
    p.add_argument('--npu',action='store_true')
    p.add_argument('--build',action='store_true',help='build CPU twin and two targets')
    p.add_argument('--binary',type=Path,help='use only your own locally compiled directory')
    p.add_argument('--only',nargs='+',choices=tuple(board))
    p.add_argument('--gnn',type=Path,help='ops-gnn root with a local 950 build in python/ops_gnn/950')
    args=p.parse_args()
    if args.only and not args.npu:p.error('use --npu for device groups')
    if args.binary and args.build:p.error('choose either an existing build or a new one')
    if args.gnn and not args.npu:p.error('--gnn needs --npu')
    if args.npu and not os.environ.get('ASCEND_RT_VISIBLE_DEVICES','').isdigit():
        p.error('one assigned 950DT is required')
    if args.only and 'industry'in args.only and not args.gnn:p.error('supply your --gnn build')
    root=args.out.resolve();root.mkdir()
    here=Path(__file__).resolve().parent
    env=dict(os.environ,TORCH_DEVICE_BACKEND_AUTOLOAD='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             MKL_NUM_THREADS='1',PYTHON=sys.executable,PYTHONPYCACHEPREFIX=str(root/'pycache'))
    def invoke(key,cmd,ctx=env):
        with (root/(key+'.log')).open('x')as f:
            sp.run(list(map(str,cmd)),cwd=root,env=ctx,stdout=f,stderr=sp.STDOUT,check=True)
        print('done',key,flush=True)
    def group(tag,script,extra=(),ctx=env):
        dest=root/(tag+'-detail')
        invoke(tag,[sys.executable,'-u',here/(script+'.py'),dest,args.seed,*extra],ctx)
        shutil.copyfile(dest/'result.json',root/(tag+'.json'))
    if not (args.npu or args.build or args.binary):
        for k,f in base.items():
            if k=='choice' and not all((here.parent/'work'/v/'trials.json').is_file() for v in ('first','second')):
                print('choice requires two device trials. See lab/README.md')
                continue
            group(k,f)
        return
    binary=args.binary.resolve() if args.binary else root/'binary'
    if not args.binary:
        invoke('compile',['bash',here/'build.sh',binary])
        group('twins','twins',[binary])
        invoke('fan_compile',['bash',here/'fan.sh',binary])
        if args.npu:
            invoke('bridge',[sys.executable,here/'link.py',binary])
            invoke('graph_bridge',[sys.executable,here/'link.py',binary,'--ge'])
    elif not args.npu:group('twins','twins',[binary])
    if not args.npu:return
    for tag in args.only or board:
        ctx=env
        if tag=='industry':
            if not args.gnn:continue
            lib=args.gnn.resolve()/'python'
            if not (lib/'ops_gnn/950/_pybind.so').is_file():raise FileNotFoundError('build the 950 extension')
            ctx=dict(env,CANN_TARGET='950',PYTHONPATH=os.pathsep.join([str(lib),env.get('PYTHONPATH','')]))
        group(tag,board[tag],[binary,'--npu'],ctx)
if __name__=='__main__':main()
