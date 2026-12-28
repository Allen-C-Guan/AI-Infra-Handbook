"""Each invocation writes to one fresh directory and measures one independent service process."""
import argparse,os,json,sys,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
def versions():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest()for p in sorted(here.iterdir())
            if p.suffix in ('.py','.txt','.json')}
def main():
    if not __debug__:raise RuntimeError('keep assertions')
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path);p.add_argument('--seed',type=int,default=471)
    p.add_argument('--npu',action='store_true')
    a=p.parse_args()
    folder=a.out.resolve();folder.mkdir();os.chdir(folder)
    os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
    os.environ.update(TORCHINDUCTOR_CACHE_DIR=str(folder/'cache'),TORCHINDUCTOR_COMPILE_THREADS='1',MAX_JOBS='1')
    import torch as t,numpy,sqlite3
    import benchmark,failure,external
    t.set_num_threads(1)
    def save(k,q):
        with (folder/(k+'.json')).open('x')as f:json.dump(q,f,allow_nan=False,separators=(',',':'))
        print('collected',k,a.seed,flush=True)
    cfg=dict(versions=versions(),seed=a.seed,torch=t.__version__,revision=t.version.git_version,
         numpy=numpy.__version__,sqlite=sqlite3.sqlite_version,device='cpu',
         arch=os.uname().machine,cpus=sorted(os.sched_getaffinity(0)),python=sys.version.split()[0])
    dev='cpu'
    if a.npu:
        import torch_npu as ext
        n=os.environ.get('ASCEND_RT_VISIBLE_DEVICES','')
        assert n.isdigit()and t.npu.device_count()==1
        t.npu.set_device(0);dev='npu:0'
        name=t.npu.get_device_name(0);assert '950DT'in name
        cfg.update(device=name,physical=int(n),ext=ext.__version__,extgit=ext.version.git_version)
    save('config',cfg)
    benchmark.measure(dev,a.seed,save)
    save('faults',failure.diagnose(dev,a.seed))
    if not a.npu:
        save('recovery',failure.restart(folder/'exits',a.seed))
        save('remote',external.case(folder/'partner.db'))
if __name__=='__main__':main()
