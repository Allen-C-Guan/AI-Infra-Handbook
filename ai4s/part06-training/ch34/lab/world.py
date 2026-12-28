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

def clocks(jobs,sync,seed,reps=17,warm=3):
    # Each pair of timestamps lives on the same host process. No cross-clock subtraction.
    def once(label):
        sync();dist.barrier();sync()
        f=jobs[label]
        start=time.perf_counter_ns();answer=f()
        submit=time.perf_counter_ns();sync();stop=time.perf_counter_ns()
        del answer
        return [(submit-start)/1e3,(stop-start)/1e3]
    rng=random.Random(seed)
    order=list(jobs);rng.shuffle(order)
    first={k:once(k)for k in order}
    samples={k:[]for k in jobs};orders=[]
    for j in range(-warm,reps):
        rng.shuffle(order)
        if j>=0:orders.append(order.copy())
        for k in order:
            a=once(k)
            if j>=0:samples[k].append(a)
    return dict(warm=warm,seed=seed,first=first,samples=samples,orders=orders)

def critical(data,case):
    ts=[v['cases'][case]['times'] for v in data['ranks']]
    assert all(q['orders']==ts[0]['orders']for q in ts)
    return {k:[max(s[1]for s in r)for r in zip(*(q['samples'][k]for q in ts),strict=True)]
        for k in ts[0]['samples']}

def measure(jobs,sync):
    # The other candidates and their inputs stay resident. These are additional live allocations.
    rows={}
    for k,f in jobs.items():
        sync();dist.barrier();sync()
        before=t.npu.memory_allocated();t.npu.reset_peak_memory_stats()
        out=f();sync()
        peak=t.npu.max_memory_allocated()-before
        held=t.npu.memory_allocated()-before
        del out;sync()
        rows[k]=[peak,held,t.npu.memory_allocated()-before]
    return rows
def equal(a,b):
    a=a.detach().cpu()
    assert a.shape==b.shape and a.dtype==b.dtype
    if not t.equal(a,b):raise AssertionError((a.shape,float((a-b).abs().max()),a.ravel()[:4],b.ravel()[:4]))
    return stamp(a)
