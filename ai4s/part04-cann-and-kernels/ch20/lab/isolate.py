"""Hold the execution boundary fixed and isolate the price of splitting the hot row."""
from device import *

def problem(name,copies,dev,lib):
    data=make(name,copies);ref,_=reference(data)
    x,d,_=(v.to(dev)for v in data)
    bound={k:Bound(lib,name,k,x,copies)for k in ['cycle','whole','cut32','cut35']}
    # Distinct mutable buffers for partial timing and for the whole operation.
    split=Bound(lib,name,'cut32',x,copies)
    jobs={k:o.run for k,o in bound.items()}
    jobs['rotate']=lambda:bound['cycle'].run(0,True)
    jobs['rotate35']=lambda:bound['cut35'].run(0,True)
    base=t.empty_like(bound['cycle'].y)
    expand=d[:,None].expand_as(x)
    jobs['row']=lambda:base.zero_().index_add_(0,d,x)
    jobs['view']=lambda:base.zero_().scatter_add_(0,expand,x)
    if split.slots:
        jobs['atomic']=lambda:bound['cut32'].run(1)
        jobs['atomic35']=lambda:bound['cut35'].run(1)
    wait=t.npu.synchronize
    for k,fn in jobs.items():
        wait();v=fn();wait();check(v,ref)
    if split.slots:
        split.run(2);wait()
        check(split.run(3),ref);wait()
        jobs['first']=lambda:split.run(2)
        jobs['last']=lambda:split.run(3)
    jobs['zero']=base.zero_
    return jobs,ref,bound

def main(folder,seed,build):
    root=Path(folder).resolve();root.mkdir()
    dev,wait,meta=setup(True);lib=library(build)
    cases={};keep={}
    topics=[(n,c)for n in PATTERNS for c in [1,16,512,2048]]
    if seed%2==0:topics.reverse()
    for i,(name,c) in enumerate(topics):
        key=f'{name}_{c}'
        jobs,ref,bound=problem(name,c,dev,lib)
        repeat=16 if c<=16 else 4
        def verify(k,v):
            if k not in ('first','last','zero'):check(v,ref)
        z=dict(expected=digest(ref),copies=c)
        for window,batch in [('single',1),('stream',repeat)]:
            # The boundary is the synchronized stream. Only the last buffer survives each burst.
            clk=z[window]=timing(jobs,wait,seed+2*i+int(batch>1),31,batch)
            print(key,window,{k:round(v,2)for k,v in clk['median'].items()},flush=True)
        for k,fn in jobs.items():
            wait();u=fn();wait();verify(k,u)
        cases[key]=z
        if name=='skew'and c in (1,512,2048):
            keep.update({key+'_'+k:f for k,f in jobs.items()})
        save(root/(key+'.json'),z)
    # Seven rounds, with an independent synchronized window even for the standalone stages.
    capture=profile(keep,root/'raw',7,seed)
    save(root/'isolate.json',dict(about=meta,cases=cases,seed=seed,**capture))
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),sys.argv[3])
