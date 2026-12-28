"""One fresh local process group per trial. No need for a network-facing rendezvous."""
from pathlib import Path
import sys,json
import torch as t
from hashlib import sha256
def sha(data):return sha256(data).hexdigest()

def stamp(v):
    a=v.detach().cpu().contiguous()
    return dict(shape=list(a.shape),dtype=str(a.dtype),head=a.flatten()[:6].tolist(),
        sha=sha(a.numpy().tobytes()),bytes=a.numel()*a.element_size())
def load(p):return json.loads(Path(p).read_text())
def save(p,z):
    with Path(p).open('x')as f:json.dump(z,f,allow_nan=False,indent=1)

import datetime as dt,os,random,time,statistics as st
import torch.distributed as dist
def trial(fn):
    if not __debug__:raise RuntimeError('keep assertions enabled')
    npu='--npu'in sys.argv
    folder=Path(sys.argv[1]).resolve();folder.mkdir()
    seed=int(sys.argv[2]);n=int(sys.argv[3])
    if n not in (2,4):raise ValueError("require two or four processes")
    if npu:
        ids=os.environ.get('ASCEND_RT_VISIBLE_DEVICES','').split(',')
        if len(set(ids))!=n or len(ids)!=n or not all(x.isdigit()for x in ids):
            raise ValueError('set one visible physical device per worker')
    t.multiprocessing.start_processes(_worker,args=(folder,seed,n,npu,fn),nprocs=n,
        start_method='spawn'if npu else 'fork')
    ranks=[load(folder/f'rank{i}.json')for i in range(n)]
    assert [v['rank']for v in ranks]==list(range(n))
    save(folder/'result.json',dict(seed=seed,n=n,ranks=ranks))

def _worker(i,root,seed,n,npu,fn):
    pool=sorted(os.sched_getaffinity(0))
    if len(pool)<n:raise ValueError('need at least one CPU per process')
    selected=set(pool[i::n])if npu else {pool[i]}
    groups=os.environ.get('LESSON_CPU_RANGES','')
    if npu and groups:
        entries=groups.split(',')
        if len(entries)!=n:raise ValueError('one host range per physical card')
        lo,hi=map(int,entries[i].split('-'))
        selected={c for c in pool if lo<=c<=hi}
        if not selected:raise ValueError('no available CPUs in the assigned range')
    os.sched_setaffinity(0,selected)
    t.set_num_threads(1)
    env=dict(device='cpu',backend='gloo',torch=t.__version__,git=t.version.git_version,
        threads=t.get_num_threads(),machine=os.uname().machine,cpus=sorted(os.sched_getaffinity(0)))
    dev='cpu'
    if npu:
        import torch_npu as ext
        if t.npu.device_count()!=n:raise ValueError('unexpected device count')
        t.npu.set_device(i)
        if '950DT'not in t.npu.get_device_name(i):raise ValueError('this trial targets 950DT')
        dev=f'npu:{i}'
        t.npu.matmul.allow_hf32=False
        env.update(physical=int(os.environ['ASCEND_RT_VISIBLE_DEVICES'].split(',')[i]),backend='hccl',device=t.npu.get_device_name(i),ext=ext.__version__,
                   revision=ext.version.git_version,hf32=t.npu.matmul.allow_hf32)
    dist.init_process_group(env['backend'],rank=i,world_size=n,init_method=(root/'rendezvous').as_uri(),
                            timeout=dt.timedelta(seconds=15 if 'short' in sys.argv else 100))
    try:
        p=root/f'work{i}';p.mkdir()
        os.chdir(p)
        sync=t.npu.synchronize if npu else lambda:None
        answer=fn(i,n,dev,p,seed,sync)
        sync()
        save(root/f'rank{i}.json',dict(rank=i,environment=env,**answer))
    finally:dist.destroy_process_group()


def timing(jobs,dev,seed,sync,align=lambda:None,count=11,warm=3):
    def once(k):
        sync();align();sync()
        a=time.perf_counter_ns();out=jobs[k]()
        b=time.perf_counter_ns();sync()
        c=time.perf_counter_ns()
        del out
        return [(b-a)/1e3,(c-a)/1e3]
    order=list(jobs);rng=random.Random(seed)
    rng.shuffle(order);first={k:once(k)for k in order}
    samples={k:[]for k in jobs};orders=[]
    for i in range(-warm,count):
        rng.shuffle(order)
        if i>=0:orders.append(order[:])
        for k in order:
            row=once(k)
            if i>=0:samples[k].append(row)
    return dict(first=first,orders=orders,samples=samples,warm=warm)
