"""Same clocks, new output every time. No profiler until after the comparisons."""
from baseline import *

def measure(pool,wait):
    sizes={}
    for key,f in pool.items():
        wait();a=t.npu.memory_allocated();t.npu.reset_peak_memory_stats()
        x=f();wait();top=t.npu.max_memory_allocated()-a
        returned=t.npu.memory_allocated()-a
        del x;wait()
        sizes[key]=[top,returned,t.npu.memory_allocated()-a]
    return sizes
def candidates(data,name,all_modes=True):
    p=boundaries(name)
    methods={k:f for k,f in native(data).items()if k not in ('offsets','lengths')}
    for k,mode,rotate,split in [('whole',4,False,False),('rotate',4,True,False),
                                 ('split',4,False,True),('page',5,False,False)]:
        plan=Plan(p,mode,-1,rotate)
        methods[k]=wrap(plan.split() if split else plan)
    if all_modes:
        for j,k in enumerate(PIPE[:4]):methods[k]=wrap(Plan(p,j,-1,True))
    return methods
def main(root,dev,wait,seed):
    assert dev!='cpu'
    lib=load_bridge(sys.argv[3])
    records={};watch={}
    for i,(name,copies)in enumerate([('skew',1),('skew',16),('skew',64),('skew',512),('skew',2048),
                                       ('even',2048),('hot',2048)]):
        data,gold=fill(dev,name,copies,2)
        methods=candidates(data,name)
        tasks=jobs(methods,data)
        times=timed_jobs(tasks,gold,wait,seed+i*2,31)
        peaks={k:measure(v,wait)for k,v in tasks.items()}
        records[f'{name}_{copies}']=dict(input=[digest(z)for z in data],times=times,peak=peaks,
                                        answers=[digest(z)for z in gold])
        if copies==2048:
            print('result',name,times['front']['median'],times['train']['median'],flush=True)
            if name=='skew':
                for k in ['serial','two','lookahead','barrier','whole','rotate','split','page','matrix','scatter']:
                    watch[k]=tasks['front'][k]
                watch['train']=tasks['train']['page']
    return dict(library=lib,records=records,events=profile(watch,root/'trace',5,seed))

if __name__=='__main__':serial(main)
