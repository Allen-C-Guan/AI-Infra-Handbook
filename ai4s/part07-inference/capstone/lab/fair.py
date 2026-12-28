"""Match segment count and replay before crediting the detector with traffic savings."""
import sys,os,random,argparse,json
from pathlib import Path
from alarm import *
class All:
    def __init__(self,args,span):
        x,u=args
        self.x=x.clone();self.u=u[:span].clone()
        self.calls=0
        for _ in range(3):self.out=self.body()
        s=t.npu.current_stream()
        s.synchronize()
        self.graph=t.npu.NPUGraph()
        with t.npu.graph(self.graph,stream=s):self.out=self.body()
        s.synchronize()
    def body(self):
        self.calls+=1
        x=self.x
        items=[]
        for i in range(len(self.u)):
            x=.5*x+self.u[i]
            items.append(x)
        return t.stack(items)
    def run(self,args,theta,span):
        x,u=args
        fields=t.zeros_like(x,device='cpu')
        hits=[0]*3;marks=[]
        for j in range(0,8,span):
            self.x.copy_(x);self.u.copy_(u[j:j+span])
            self.graph.replay()
            x=self.out[-1]
            cpu=self.out.cpu()
            for k,row in enumerate(cpu.amax(2).tolist()):
                for i,n in enumerate(row):
                    if n>=theta and not hits[i]:
                        hits[i]=j+k+1
                        fields[i].copy_(cpu[k,i])
            marks.append([j+span,clock(),hits.copy()])
        return hits,fields,marks,8*3*x.shape[1]*4
def test(n,seed):
    a,ref=inputs(n,seed,'npu:0')
    expected_ids,target=expected(ref,4)
    sync=t.npu.synchronize
    jobs={};setup={}
    for s in [2,4,8]:
        for k in ['all','hit']:
            name=k+str(s)
            sync();start=clock()
            jobs[name]=All(a,s)if k=='all'else Bucket(a,s,True)
            sync();setup[name]=(clock()-start)/1000
    rng=random.Random(n+seed)
    keys=list(jobs)
    trials=[]
    for i in range(-3,13):
        rng.shuffle(keys)
        row={}
        for k in keys:
            p=jobs[k];s=int(k[-1])
            sync()
            before=t.npu.memory_allocated()
            t.npu.reset_peak_memory_stats()
            start=clock()
            ids,fields,times,volume=(p.run(a,4.,s)if k.startswith('all')else solve(p,a,4.,s))
            sync();end=clock()
            assert expected_ids==ids and t.equal(fields,target)
            events=[[j,(z-start)/1000,marks]for j,z,marks in times]
            row[k]=dict(first=events[0][1],empty=events[-1][1],total=(end-start)/1000,
                        events=events,bytes=volume,output=sha(fields),peak=t.npu.max_memory_allocated()-before)
            assert p.calls==4
        trials.append(row)
    return dict(n=n,seed=seed,setup=setup,trials=trials)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('keep assertions')
    import torch_npu as ext
    assert os.environ.get('ASCEND_RT_VISIBLE_DEVICES','').isdigit()and t.npu.device_count()==1
    t.npu.set_device(0);t.set_num_threads(1)
    assert '950DT' in t.npu.get_device_name(0)
    def hashfile(f):return hashlib.sha256(f.read_bytes()).hexdigest()
    p=Path(__file__).resolve()
    out=dict(torch=t.__version__,extension=ext.__version__,device=t.npu.get_device_name(0),script=hashfile(p),
             model=hashfile(p.with_name('alarm.py')),warm=3)
    with t.npu.stream(t.npu.Stream()):
        out['results']=[test(n,seed)for seed in (701,702,703)for n in (32,65536)]
    with Path(sys.argv[1]).open('x')as f:json.dump(out,f,separators=(',',':'))
    print('matching buckets verified',flush=True)
