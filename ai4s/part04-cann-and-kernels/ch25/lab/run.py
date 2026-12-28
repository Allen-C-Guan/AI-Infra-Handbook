"""Run from ch25. All new results and compiler work directories remain under OUT."""
from pathlib import Path
import argparse,os,shutil,subprocess as sp,sys

board=dict(units='ascend',workspace='workspace',device='bench',boundary='boundary',
           fleet='fleet',lease='lease',graph='graph',isolate='isolate',lower='lower')
def main():
    if not __debug__:raise RuntimeError('assertions required')
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--seed',type=int,default=251)
    p.add_argument('--full',action='store_true')
    p.add_argument('--frontend',type=Path)
    p.add_argument('--npu',action='store_true')
    p.add_argument('--only',choices=tuple(board),nargs='+')
    p.add_argument('--cuda',action='store_true')
    a=p.parse_args()
    if a.npu and not os.environ.get('ASCEND_RT_VISIBLE_DEVICES','').isdigit():
        p.error('one assigned 950DT required')
    if a.npu and a.cuda:p.error('separate accelerator environments')
    if (a.npu or a.cuda)and (a.frontend or a.full):p.error('separate CPU experiment environment')
    if a.only and not a.npu:p.error('--only is for the NPU group')
    root=a.out.resolve();root.mkdir()
    here=Path(__file__).resolve().parent
    base=dict(os.environ,TORCH_DEVICE_BACKEND_AUTOLOAD='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        MKL_NUM_THREADS='1',TORCHINDUCTOR_COMPILE_THREADS='1',TORCHINDUCTOR_CACHE_DIR=str(root/'inductor'),
        TORCHINDUCTOR_FX_GRAPH_CACHE='0',TORCHINDUCTOR_AUTOGRAD_CACHE='0')
    def item(tag,name,extra=(),env=base):
        dest=root/(tag+'-detail')
        with (root/(tag+'.log')).open('x')as f:
            sp.run([sys.executable,str(here/(name+'.py')),str(dest),str(a.seed),*extra],
                   cwd=root,env=env,stdout=f,stderr=sp.STDOUT,check=True)
        shutil.copyfile(dest/'result.json',root/(tag+'.json'))
        print('done',tag,flush=True)
    if a.npu:
        for tag in (a.only or board):item(tag,board[tag],['--npu'])
        return
    if a.cuda:
        item('cuda','public',['--cuda'])
        return
    for tag in ('intro','validate'):item(tag,tag)
    if all((here.parent/'work'/f/'device.json').exists() for f in ('first','second')):item('replay','choices')
    if a.full:
        item('host','bench')
        item('compiler','compiler')
    if a.frontend:item('public_cpu','public',env=dict(base,PYTHONPATH=str(a.frontend.resolve())))
if __name__=='__main__':main()
