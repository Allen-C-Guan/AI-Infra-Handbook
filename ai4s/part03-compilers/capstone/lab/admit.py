"""Host entry with and without checks for all three algorithms. Independent clock, CPU only."""
from serve import *
from torch._dynamo.backends.registry import lookup_backend
def main(dest,seed):
    root=Path(dest).resolve();root.mkdir()
    os.environ['TORCHINDUCTOR_CACHE_DIR']=str(root/'cache')
    bind();data={}
    for t0,case in enumerate([(8,128,256),(32,2048,32768)]):
        t._dynamo.reset()
        z,host,g,truth=shape_case(*case)
        jobs={}
        logs={}
        for policy in ('pairs','rows','grid'):
            for checked in (False,True):
                tag=policy+('_admit' if checked else '_ready')
                log=logs[tag]=[]
                if checked:f=service(policy,1<<24,compile_target=lookup_backend('inductor'),trace=log)
                else:f=make(log,policy,lookup_backend('inductor'),validated=True)
                jobs[tag]=lambda fn=f:(fn(*host),)
        for op in (pairs,rows,grid):
            k='eager_'+op.__name__
            jobs[k+'_admit']=lambda f=service(op.__name__,1<<24,eager=True):(f(*host),)
            jobs[k+'_ready']=lambda f=op:(f(*host),)
        def check(k,out):compare(out,truth[:1])
        timing=time_jobs(jobs,lambda:None,check,seed+t0)
        for key,items in logs.items():
            action='original' if key.startswith('pairs')else key.split('_')[0]
            assert len(items)==1 and items[0]['decision']==action
        data[str(case[2])]=dict(graphs=logs,input=z,timing=timing)
        print('TEST',case,timing['median'],flush=True)
    save(root/'result.json',data)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
