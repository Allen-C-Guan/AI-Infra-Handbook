"""One local coordinator with a private directory. Optional single NPU."""
import argparse,hashlib,json,sys,os,sqlite3
from pathlib import Path
base=Path(__file__).resolve().parent
def versions():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest()for p in sorted(base.iterdir())if p.suffix in ('.py','.json','.txt')}
def streams(t,seed):
    def take(g):return t.randint(-8,9,(8,),generator=g).tolist()
    g=t.Generator().manual_seed(seed)
    first=take(g)
    state=g.get_state()
    next_values=take(g)
    restart=t.Generator().manual_seed(seed)
    wrong=take(restart)
    restart.set_state(state)
    correct=take(restart)
    assert first==wrong and correct==next_values
    return dict(first=first,next=next_values,reseed=wrong,resume=correct,bytes=state.numel()*state.element_size())
def main():
    if not __debug__:raise RuntimeError('keep assertions')
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('--seed',type=int,default=391)
    p.add_argument('--npu',action='store_true')
    a=p.parse_args()
    d=a.output.resolve();d.mkdir()
    os.chdir(d)
    os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
    from crash import execute
    from streams39 import t,all_trials,np
    t.set_num_threads(1)
    cfg=dict(seed=a.seed,versions=versions(),device='cpu',torch=t.__version__,commit=t.version.git_version,
          python=sys.version.split()[0],numpy=np.__version__,sqlite=sqlite3.sqlite_version,
          machine=os.uname().machine,cpus=sorted(os.sched_getaffinity(0)))
    def save(k,v):
        with (d/(k+'.json')).open('x')as f:json.dump(v,f,allow_nan=False,indent=1)
    dev='cpu'
    if a.npu:
        card=os.environ.get('ASCEND_RT_VISIBLE_DEVICES','')
        if not card.isdigit():p.error('require one idle device')
        import torch_npu as ext
        if t.npu.device_count()!=1:p.error('unexpected visible devices')
        t.npu.set_device(0)
        cfg.update(device=t.npu.get_device_name(0),physical=int(card),extension=ext.__version__,revision=ext.version.git_version)
        if '950DT'not in cfg['device']:p.error('device experiment targets 950DT')
        dev='npu:0'
    save('config',cfg)
    if not a.npu:
        save('random',streams(t,a.seed))
        result=execute(d/'tests',a.seed)
        save('control',result)
    evidence=all_trials(d,dev,a.seed)
    save('streams',evidence)
    print('verified',a.seed,dev)
if __name__=='__main__':main()
