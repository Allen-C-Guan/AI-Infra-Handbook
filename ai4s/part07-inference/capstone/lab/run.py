"""One process, one stream, eager and optionally captured. Output is a private host result."""
from pathlib import Path
import os,json,sys,hashlib,argparse,random
root=Path(__file__).resolve().parent
def versions():
    return {k:hashlib.sha256((root/k).read_bytes()).hexdigest()for k in ['requirements.txt','alarm.py','run.py']}
def run(dev,n,seed):
    sync=t.npu.synchronize if dev!='cpu'else lambda:None
    args,target=inputs(n,seed,dev)
    wanted,fields=expected(target,4.)
    assert wanted==[2,0,5]
    sync()
    plans={'stream':(None,1),'pack':(None,8)}
    cold={}
    for graph in ([False,True]if dev!='cpu'else [False]):
        for size in (2,4,8):
            name=('graph'if graph else 'local')+str(size)
            sync()
            start=clock()
            p=Bucket(args,size,graph)
            sync()
            cold[name]=(clock()-start)/1000
            plans[name]=(p,size)
    def sample(name):
        plan,span=plans[name]
        sync()
        initial=None
        if dev!='cpu':
            initial=t.npu.memory_allocated();t.npu.reset_peak_memory_stats()
        start=clock()
        ids,grid,times,volume=solve(plan,args,4.,span)
        sync()
        total=(clock()-start)/1000
        assert ids==wanted and t.equal(grid,fields)
        extra=t.npu.max_memory_allocated()-initial if initial is not None else None
        timeline=[[k,(z-start)/1000,h]for k,z,h in times]
        ready=[next((time for _,time,seen in timeline if seen[i]),timeline[-1][1])for i in range(3)]
        return dict(frames=ids,first=ready[0],second=ready[2],empty=ready[1],total=total,bytes=volume,peak=extra,
                    events=timeline,output=sha(grid))
    warm=3;names=list(plans);rng=random.Random(seed+n)
    first={k:sample(k)for k in names}
    order=[];samples={k:[]for k in names}
    for i in range(-warm,13):
        rng.shuffle(names)
        order.append(names.copy())
        for name in names:
            row=sample(name)
            if i>=0:samples[name].append(row)
    return dict(n=n,seed=seed,target=sha(target),maxima=target.amax(2).tolist(),
             output=sha(fields),preview=fields[:,:8].tolist(),bad=mistakes(args,target,dev!='cpu'),
             first=first,warm=warm,order=order,cold=cold,
             calls={k:p.calls for k,(p,_)in plans.items()if p},samples=samples)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('keep assertions')
    a=argparse.ArgumentParser()
    a.add_argument('folder',type=Path);a.add_argument('--seed',default=701,type=int);a.add_argument('--npu',action='store_true')
    opt=a.parse_args();folder=opt.folder.resolve();folder.mkdir();os.chdir(folder)
    os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
    from alarm import *
    t.set_num_threads(1)
    dev='cpu'
    cfg=dict(device=dev,torch=t.__version__,revision=t.version.git_version,python=sys.version.split()[0],
             seed=opt.seed,cpus=sorted(os.sched_getaffinity(0)),files=versions())
    if opt.npu:
        import torch_npu as ext
        idx=os.environ.get('ASCEND_RT_VISIBLE_DEVICES','')
        assert idx.isdigit()and t.npu.device_count()==1
        t.npu.set_device(0);dev='npu:0'
        cfg.update(device=t.npu.get_device_name(0),physical=int(idx),ext=ext.__version__,git=ext.version.git_version)
        assert '950DT'in cfg['device']
        with t.npu.stream(t.npu.Stream()):results=[run(dev,n,opt.seed)for n in (32,65536)]
    else:results=[run(dev,n,opt.seed)for n in (32,65536)]
    with (folder/'report.json').open('x')as f:json.dump(dict(config=cfg,records=results),f,separators=(',',':'))
    print('verified seven',dev,opt.seed,flush=True)
