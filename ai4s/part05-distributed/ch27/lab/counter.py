"""Reverse the sizes and change their ratio. The profiler count is an observation."""
from world import *
from events import watch
from vary import prepare
def run(i,n,dev,p,seed,sync):
    assert n==2 and dev!='cpu'
    jobs={};answers={}
    for cut in [4096,61440,49152,16384,32768]:
        pool,ref=prepare(i,dev,65536,37,cut)
        for name in ('native_g','native_r','pair_g'):
            k=str(cut)+'/'+name
            answers[k]=equal(pool[name](),ref[name])
            jobs[k]=pool[name]
    out=watch(jobs,p,sync,seed)
    out['answers']=answers
    return out
if __name__=='__main__':trial(run)
