"""Reproduce the CPU experiment suite, keeping traces and generated code below one new path."""
import argparse,os,subprocess,sys,shutil
from pathlib import Path
def main():
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--lower',action='store_true')
    p.add_argument('--timing',action='store_true')
    p.add_argument('--seed',type=int,default=1223)
    a=p.parse_args()
    folder=a.folder.resolve();folder.mkdir()
    env=dict(os.environ,TORCH_DEVICE_BACKEND_AUTOLOAD='0',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',TORCHINDUCTOR_COMPILE_THREADS='1',TORCHINDUCTOR_FX_GRAPH_CACHE='0',
        TORCHINDUCTOR_CACHE_DIR=str(folder/'cache'))
    def invoke(module,key,*args):
        command=[sys.executable,str(Path(__file__).with_name(module+'.py')),*map(str,args)]
        with (folder/(key+'.log')).open('x')as log:
            subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        print('complete',key,flush=True)
    for module,key in [('recorder','capture'),('meaning','meaning'),('limits','limits')]:
        invoke(module,key,folder/(key+'.json'))
    invoke('device','ready','cpu',folder/'ready.jsonl','--trace',folder/'profile')
    if a.lower:
        for key,names in [('mesh','implicit explicit deliver gaps'),('fft','fft8 fft9'),
                   ('time','last history stop'),('training','pin'),('bridge','')]:
            out=folder/key
            invoke('bridge' if key=='bridge' else 'lower',key,out,*names.split())
            shutil.copyfile(out/'record.json',folder/(key+'.json'))
        invoke('device','compiled','cpu',folder/'compiled.jsonl','--mode','compiled','--trace',folder/'profile')
    if a.timing:
        invoke('measure','latency',folder/'times',a.seed)
        shutil.copyfile(folder/'times/record.json',folder/'latency.json')
if __name__=='__main__':main()
