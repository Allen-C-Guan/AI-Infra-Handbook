"""Use a new experiment directory. No automatic download or device choice."""
from pathlib import Path
import argparse,sys,os,subprocess,shutil
def main():
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser()
    p.add_argument('directory',type=Path)
    p.add_argument('--npu',action='store_true')
    p.add_argument('--full',action='store_true',help='real NVIDIA model with matching optional packages')
    p.add_argument('--data',type=Path,help='original cylinder_flow/valid.tfrecord, for CPU --full only')
    p.add_argument('--lower',action='store_true',help='CPU Inductor code and allocations')
    p.add_argument('--timing',action='store_true',help='edge-size series with actual compilation')
    p.add_argument('--large',action='store_true',help='100k nodes and 600k edges, extra memory required')
    p.add_argument('--seed',type=int,default=171)
    a=p.parse_args()
    if a.data and (not a.full or a.npu):p.error('public data is a CPU --full option')
    if a.npu and a.lower:p.error('--lower is a CPU option')
    root=a.directory.resolve();root.mkdir()
    env=dict(os.environ,TORCH_DEVICE_BACKEND_AUTOLOAD='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
        TORCHINDUCTOR_CACHE_DIR=str(root/'cache'),TORCHINDUCTOR_COMPILE_THREADS='1',WARP_CACHE_PATH=str(root/'warp'))
    for key in ['TORCH_LOGS','TORCH_COMPILE_DEBUG','TORCHINDUCTOR_FX_GRAPH_CACHE','TORCHINDUCTOR_AUTOGRAD_CACHE',
                'DUMP_GE_GRAPH','DUMP_GRAPH_PATH','DUMP_GRAPH_LEVEL']:env.pop(key,None)
    def run(name,tag,*args,folder=False):
        out=root/(tag+('-detail'if folder else '.json'))
        with (root/(tag+'.log')).open('x')as stream:
            subprocess.run([sys.executable,str(Path(__file__).resolve().with_name(name+'.py')),str(out),*map(str,args)],
                cwd=root,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
        if folder:shutil.copyfile(out/'result.json',root/(tag+'.json'))
        print('finished',tag,flush=True)
    name='npu'if a.npu else 'cpu'
    if a.npu:
        if not env.get('ASCEND_RT_VISIBLE_DEVICES','').isdigit():p.error('select one assigned NPU')
        run('device','device',folder=True)
    else:
        for k in ['guard','spectral','paths']:run(k,k)
        if a.lower:run('observe','native',folder=True)
    if a.timing:run('series',name,name,a.seed,folder=True)
    if a.large:
        run('capacity','largege'if a.npu else 'large',name,folder=True)
        if a.npu:
            for k in (['base','fx']if a.seed%2 else ['fx','base']):run('resident','cold_'+k,k)
            run('tile','tile',a.seed)
    if a.full:
        if a.npu:run('full_device','whole_npu',a.seed,folder=True)
        else:
            run('learning','learning')
            run('complete','complete',a.seed,a.data.resolve()if a.data else '-',*([]if a.lower else ['--quick']),folder=True)
if __name__=='__main__':main()
