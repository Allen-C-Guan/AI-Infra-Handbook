"""Invoke once per new process. Parent launch and worker entry timestamps share a monotonic clock."""
import time
entry=time.perf_counter_ns()
import json,random,hashlib,sys,os,argparse,subprocess,traceback
from pathlib import Path
root=Path(__file__).resolve().parent
def read(f):return json.loads(f.read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def versions():return {k:sha(root/k) for k in ('plan.json','run.py','candidate.py','requirements.txt')}
def init(npu):
    os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
    import torch as t
    t.set_num_threads(1)
    cfg=dict(torch=t.__version__,git=t.version.git_version,device='cpu',cpus=sorted(os.sched_getaffinity(0)),
             python=sys.version.split()[0],machine=os.uname().machine,source=versions())
    dev='cpu';wait=lambda:None
    if npu:
        import torch_npu as ext
        idx=os.environ.get('ASCEND_RT_VISIBLE_DEVICES','')
        assert idx.isdigit()and t.npu.device_count()==1
        t.npu.set_device(0)
        dev='npu:0';wait=t.npu.synchronize
        cfg.update(device=t.npu.get_device_name(0),physical=int(idx),ext=ext.__version__,revision=ext.version.git_version)
        assert '950DT'in cfg['device']
    return t,cfg,dev,wait

def run(seed,npu,folder,launch):
    now=time.perf_counter_ns
    plan=read(root/'plan.json')
    assert sha(root/'plan.json')=='2e44ee80f06935293de19f4f4f5a691dae67f8397789b1f4f4f0c27a23db8147'
    valid=plan['train_process_seeds']+plan['second_process_seeds']
    t,cfg,dev,wait=init(npu)
    from candidate import workload,execute,sha as tensor_sha
    import numpy
    cfg.update(numpy=numpy.__version__,seed=seed,entry=entry,launch=launch,pid=os.getpid(),loaded=now())
    width=plan['widths'][0 if seed in plan['train_process_seeds']else 1]
    groups=plan['groups'];arms=plan['arms']
    selected=seed in valid
    requests={k:workload(seed,width,k,dev)for k in groups}
    wait()
    cfg.update(width=width,registered=selected,inputs_ready=now())
    meta={k:r[2]for k,r in requests.items()}
    def once(k,arm):
        values,ref,_=requests[k]
        wait()
        if npu:
            base=t.npu.memory_allocated()
            t.npu.reset_peak_memory_stats()
        start=now()
        answer=execute(arm,values)
        post=now()
        cpu=answer.to(device='cpu',copy=True).contiguous()
        wait()
        stop=now()
        extra=t.npu.max_memory_allocated()-base if npu else None
        valid_answer=t.equal(cpu,ref)
        row=dict(group=k,arm=arm,start=start,post=post,end=stop,us=(stop-start)/1000,
                 peak=extra,answer=tensor_sha(cpu),ok=valid_answer,timeout=stop-start>1000*plan['timeout_us'])
        if not valid_answer:
            (folder/'invalid.json').write_text(json.dumps(row))
            raise ValueError('trajectory differs')
        return row
    rng=random.Random(seed)
    keys=[(g,a) for g in groups for a in arms]
    rng.shuffle(keys)
    cold=[once(*item)for item in keys]
    warm=[];rounds=[]
    for i in range(-plan['warmup'],plan['rounds']):
        rng.shuffle(keys)
        rows=[once(*item)for item in keys]
        (warm if i<0 else rounds).append(rows)
    other=plan['widths'][int(width==plan['widths'][0])]
    requests={'stable':workload(seed+1000,other,'stable',dev)}
    changed=[once('stable',a)for a in arms]
    return dict(config=cfg,inputs=meta,first=cold,warm=warm,rounds=rounds,new_width=other,
                new_inputs=requests['stable'][2],new=changed,completed=now())
def main():
    if not __debug__:raise RuntimeError('keep assertions')
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path);ap.add_argument('--seed',type=int,default=451);ap.add_argument('--npu',action='store_true')
    ap.add_argument('--worker',type=int);args=ap.parse_args()
    folder=args.folder.resolve()
    if args.worker is None:
        folder.mkdir();os.chdir(folder)
        cmd=[sys.executable,root/'run.py',folder,'--seed',str(args.seed)]+(['--npu']if args.npu else [])
        launch=time.perf_counter_ns()
        p=subprocess.run(cmd+['--worker',str(launch)])
        if p.returncode:
            (folder/'failure.json').write_text(json.dumps(dict(seed=args.seed,code=p.returncode,launch=launch)))
            raise SystemExit(1)
        return
    try:
        out=run(args.seed,args.npu,folder,args.worker)
        with (folder/'report.json').open('x')as f:json.dump(out,f,separators=(',',':'),allow_nan=False)
        print('valid trajectory',args.seed,args.npu,flush=True)
    except BaseException:
        (folder/'error.txt').write_text(traceback.format_exc())
        raise
if __name__=='__main__':main()
