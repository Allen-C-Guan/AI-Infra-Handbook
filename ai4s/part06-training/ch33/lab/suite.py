"""Run four measurements in a single two-process group. Join is isolated."""
import gradient,messages,pairwise,watch
from world import *
def all_cases(i,n,dev,path,seed,sync):
    result={}
    for name,module in [('gradient',gradient),('messages',messages),('pairwise',pairwise),('watch',watch)]:
        p=path/name;p.mkdir()
        sync();dist.barrier();sync()
        result[name]=module.run(i,n,dev,p,seed,sync)
    return result
if __name__=='__main__':trial(all_cases)
