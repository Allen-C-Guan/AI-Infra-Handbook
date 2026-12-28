"""Generate host evidence, or validate a freshly trained host file on one assigned board."""
import os,sys,json,hashlib,argparse
from pathlib import Path
here=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def versions():
    return {str(p.relative_to(here)):sha(p)for folder in (here,here/'recv26')for p in sorted(folder.iterdir())
           if p.suffix in ('.py','.cpp','.h','.sh','.txt')or p.name=='protocol.json'}
def run():
    if not __debug__:raise RuntimeError('keep assertions')
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path);p.add_argument('--seed',type=int,default=461)
    p.add_argument('--trained',type=Path);p.add_argument('--binary',type=Path);p.add_argument('--gnn',type=Path)
    a=p.parse_args()
    paths=[f.resolve()if f else None for f in (a.trained,a.binary,a.gnn)]
    board=bool(paths[0])
    assert all(paths)or not any(paths)
    out=a.folder.resolve();out.mkdir();os.chdir(out)
    os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
    import torch as t,numpy
    t.set_num_threads(1)
    from plate import digest,identity,mesh
    import learn,bench,device
    def write(name,q):
        with (out/(name+'.json')).open('x')as f:json.dump(q,f,separators=(',',':'),allow_nan=False)
    cfg=dict(versions=versions(),torch=t.__version__,revision=t.version.git_version,device='cpu',seed=a.seed,
        arch=os.uname().machine,python=sys.version.split()[0],cpus=sorted(os.sched_getaffinity(0)),numpy=numpy.__version__)
    dev='cpu';g=mesh()
    if board:
        import torch_npu as ext
        idx=os.environ.get('ASCEND_RT_VISIBLE_DEVICES','')
        assert idx.isdigit() and t.npu.device_count()==1
        t.npu.set_device(0);dev='npu:0'
        assert '950DT'in t.npu.get_device_name(0)
        t.npu.matmul.allow_hf32=False
        cfg.update(device=t.npu.get_device_name(0),physical=int(idx),ext=ext.__version__,extgit=ext.version.git_version)
        learned=json.loads(paths[0].read_text());assert learned['seed']==a.seed
        assert identity(g)==learned['graph']
        cfg.update(train_sha=sha(paths[0]))
    else:
        learned=learn.prepare(a.seed);write('learned',learned)
        weights={'native':None,**{k:t.tensor(v,dtype=t.double)for k,v in learned['weights'].items()}}
        cfg.update(train_sha=sha(out/'learned.json'))
        import checks
        write('checks',checks.extra(g,weights,a.seed))
        write('paths',dict(science=bench.compare_science(weights,g,a.seed),train=bench.fit_cost(weights,g,a.seed),
                           model=bench.simulation(weights,g,a.seed)))
    cfg.update(graph=identity(g),weight={k:digest(t.tensor(v,dtype=t.double))for k,v in learned['weights'].items()})
    write('config',cfg)
    write('router',device.verify_router(dev))
    write('precision',device.precision(learned,dev))
    if board:write('plate',device.plate_board(learned,dev))
    write('receiver',device.receiver(a.seed,dev,*paths[1:]))
    print('validated graph backend',dev,a.seed,flush=True)
if __name__=='__main__':run()
