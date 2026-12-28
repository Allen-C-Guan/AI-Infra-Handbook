"""Trace in a separate process. Inspect completed requests, never mix trace time with the clock."""
from vary import prepare
from world import *
from decimal import Decimal as D

def watch(jobs,p,sync,seed):
    import torch_npu as ext
    pr=ext.profiler
    for f in jobs.values():f();sync()
    conf=pr._ExperimentalConfig(profiler_level=pr.ProfilerLevel.Level1)
    order=[];keys=list(jobs)
    rng=random.Random(seed)
    sync();dist.barrier();sync()
    with pr.profile(activities=[pr.ProfilerActivity.CPU,pr.ProfilerActivity.NPU],record_shapes=True,
         experimental_config=conf,on_trace_ready=pr.tensorboard_trace_handler(str(p/'trace'))):
        for _ in range(2):
            rng.shuffle(keys)
            for key in keys:
                dist.barrier();sync()
                with t.profiler.record_function('field27/'+key):
                    out=jobs[key]();sync()
                order.append(key)
                del out
    path,=(p/'trace').rglob('trace_view.json')
    events=[r for r in json.loads(path.read_text(),parse_float=str)if r.get('ph')=='X']
    windows=sorted((D(e['ts']),D(e['ts'])+D(e['dur']),e['name'].split('/',1)[1])
          for e in events if e['name'].startswith('field27/'))
    assert order==[k for a,b,k in windows]
    start=windows[0][0]
    records=[]
    for a,b,k in windows:
        match=[]
        for e in events:
            when=D(e['ts'])
            if not a<=when<b or when+D(e['dur'])>b+D('.02'):continue
            name=e['name']
            if any(w in name.lower()for w in ('hccl','c10d','aclnn','hcom_','allgather','reducescatter')):
                attrs={key:e['args'][key]for key in ('rank_size','alg_type','data_type','count')if key in e.get('args',{})}
                match.append([name,str(when-start),str(e['dur']),attrs])
        records.append(dict(case=k,left=str(a-start),right=str(b-start),events=match))
    return dict(windows=records,sha=sha(path.read_bytes()))
def run(i,n,dev,p,seed,sync):
    assert n==2 and dev!='cpu'
    jobs={}
    for label,m,c,a in [('large',65536,37,4096),('short',4096,37,256)]:
        q,ref=prepare(i,dev,m,c,a)
        for k,f in q.items():
            equal(f(),ref[k])
            jobs[label+'/'+k]=f
    return watch(jobs,p,sync,seed)
if __name__=='__main__':trial(run)
