"""Complete forward + given adjoint. Interleave comparable calls only."""
from ascend import *

def suite(n,h,dev):
    a=example(n,h,n,n,32,'empty').on(dev,t.float32)
    gold=reference(a)
    # SDPA gets a materialized mask. Test before including it in any timed alternatives.
    funcs=dict(explicit=explicit,sdpa=sdpa,stream=stream(32))
    if dev!='cpu':funcs.update(repair32=restored(32),repair96=restored(96))
    errors={};excluded={}
    jobs={'learn':{},'train':{}}
    for goal in jobs:
        for k,fn in funcs.items():
            if goal=='train' and k in ('stream','repair96'):continue
            key=k if goal=='learn' or k!='repair32' else 'fixed'
            f=lambda fn=fn,goal=goal:run(fn,a,goal)
            label=goal+'_'+key
            try:
                y=f()
                errors[label]=check(y,gold[:len(y)],.0001)
            except (AssertionError,RuntimeError)as e:
                if k!='sdpa':raise
                excluded[label]=[type(e).__name__,str(e)[:250]]
                continue
            jobs[goal][key]=f
    return jobs,dict(input=a.describe(),errors=errors,excluded=excluded)

def main(root,dev,wait,seed):
    cases={};watch={}
    for n in ([16,32,48] if dev=='cpu'else [32,64,96,160]):
        jobs,r=suite(n,4,dev)
        all_jobs={goal+'_'+k:f for goal,pool in jobs.items()for k,f in pool.items()}
        r['times']={goal:timing(pool,wait,seed+n,21)for goal,pool in jobs.items()}
        if dev!='cpu':
            r['memory']=memory(all_jobs,wait)
            if n==96:
                watch={k:v for k,v in all_jobs.items()if k in ('learn_sdpa','learn_explicit','train_fixed','learn_repair96')}
        print(n,r['times']['learn']['median'],r['excluded'],flush=True)
        cases[n]=r
    trace=profile(watch,root/'trace',2,seed)if watch else None
    return dict(cases=cases,events=trace)
if __name__=='__main__':serial(main)
