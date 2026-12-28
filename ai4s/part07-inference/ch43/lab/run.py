"""Use a fresh output directory. CPU and NPU runs use the same logical request identities."""
import os,sys,json,argparse,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
def versions():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest()for p in sorted(root.iterdir())if p.suffix in ('.py','.txt','.json')}
def main():
    if not __debug__:raise RuntimeError('keep assertions enabled')
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path);p.add_argument('--seed',type=int,default=431);p.add_argument('--npu',action='store_true')
    a=p.parse_args();d=a.folder.resolve();d.mkdir();os.chdir(d)
    os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
    import torch as t,numpy as np,sqlite3
    t.set_num_threads(1)
    env=dict(seed=a.seed,versions=versions(),device='cpu',torch=t.__version__,revision=t.version.git_version,
             python=sys.version.split()[0],machine=os.uname().machine,cpus=sorted(os.sched_getaffinity(0)),
             numpy=np.__version__,sqlite=sqlite3.sqlite_version)
    dev='cpu'
    if a.npu:
        import torch_npu as ext
        card=os.environ.get('ASCEND_RT_VISIBLE_DEVICES','')
        if not card.isdigit()or t.npu.device_count()!=1:p.error('assign one idle NPU')
        t.npu.set_device(0)
        dev='npu:0';env.update(device=t.npu.get_device_name(0),physical=int(card),ext=ext.__version__,extgit=ext.version.git_version)
        if '950DT'not in env['device']:p.error('target is 950DT')
    def save(name,r):
        with (d/(name+'.json')).open('x')as f:json.dump(r,f,allow_nan=False,separators=(',',':'))
    import trials,faults
    from ports import Weather,jobs
    save('config',env)
    known=json.loads((root/'known.json').read_text())
    reports=trials.histories(dev,known['seed'])
    for group in reports.values():
        step=group['step']
        assert [[e['key'],e['base']+1,e['slot']]for e in step['log']if e['op']=='lease']==known['order']
        for k,v in step['frames'].items():
            assert v['values']==[known['frames'][k][s]for s in ('x','v')]
            assert all(v[s]==known['frames'][k][s]for s in ('draw','history'))
    save('cases',reports)
    port=Weather(dev,a.npu)
    probe=faults.exercise(port,a.seed)
    sig=('two-field','r1','fp32','none',port.schema)
    save('unsafe',dict(probe=probe,versions=faults.version(port,a.seed),alias=port.bad(sig),
         wide=Weather(dev,a.npu,1025).plan(sig,2).backend,rows=port.plan(sig,3).backend))
    if not a.npu:save('restart',faults.restart(a.seed,trials.independent(jobs(a.seed))))
    save('nine',trials.bench(dev,a.seed))
    save('one',trials.bench(dev,a.seed,True))
    print('runtime verified',a.seed,dev,flush=True)
if __name__=='__main__':main()
