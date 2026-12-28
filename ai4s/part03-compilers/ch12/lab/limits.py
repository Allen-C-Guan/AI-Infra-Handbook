"""One code object, three input signatures and three variants; no code generation."""
import sys,torch as t
from recorder import Observe
from fields import mesh,mesh_args,store
def trial(reset):
    t._dynamo.reset()
    log=Observe()
    def make(expand,keep):
        def call(x,i,j,w):return mesh(x,i,j,w,expand,keep)
        return call
    programs=[make(*flags)for flags in ((False,False),(True,False),(False,True))]
    assert len({id(p.__code__)for p in programs})==1
    result=[]
    for n in [0,2,3]:
        if reset:t._dynamo.reset()
        args=mesh_args(n)
        for k,p in enumerate(programs):
            log.request=len(result)
            try:out=t.compile(p,backend=log,fullgraph=True,dynamic=False)(*args)
            except t._dynamo.exc.FailOnRecompileLimitHit as err:
                result.append([len(args[1]),k,len(log.graphs),type(err).__name__]);continue
            t.testing.assert_close(out,p(*args))
            result.append([len(args[1]),k,len(log.graphs),'ok'])
    return result
if __name__=='__main__':
    store(sys.argv[1],dict(limit=t._dynamo.config.recompile_limit,together=trial(False),separate=trial(True)))
