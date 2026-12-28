"""Falsify the stride-only hypothesis without changing a single requested value."""
from shared import *
def shapes(i,f):
    a=i[:,None].expand(-1,f)
    narrow=i[:,None].clone().expand(-1,f)
    every=t.stack((i,i),1).flatten()[::2,None].expand(-1,f)
    return {'one':a,'two':narrow,'skip':every,'full':a.contiguous()}
def main(folder,seed):
    dev,wait,meta=setup(True)
    root=Path(folder).resolve();root.mkdir()
    host=generate(4096,37,'shuffled');y=gold(host)[0]
    q=to(host,dev)
    src=shapes(q.s,37);dst=shapes(q.d,37)
    m=q.x.index_select(0,q.s)*q.w
    select=host.x[host.s]
    calls={};signatures={}
    for k in src:
        i=src[k];d=dst[k]
        check(i,host.s[:,None].expand(-1,37))
        check(d,host.d[:,None].expand(-1,37))
        signatures[k]=dict(stride=list(i.stride()),storage=i.untyped_storage().nbytes(),
                            shape=list(i.shape),data=info(i),dst=info(d))
        calls[k+'_get']=lambda a=i:q.x.gather(0,a)
        calls[k+'_add']=lambda a=d:t.zeros_like(q.x).scatter_add_(0,a,m)
    result=dict(about=meta,signatures=signatures,groups={})
    for strict in [False,True]:
        try:
            t.use_deterministic_algorithms(strict)
            for k,fn in calls.items():check(fn(),select if k.endswith('get')else y)
            wait()
            group=result['groups'][str(strict)]=dict(enabled=t.are_deterministic_algorithms_enabled(),
                     clock=timing(calls,wait,seed,31,4))
            group['profile']=profile(calls,root/str(strict),n=5,seed=seed)
            for u in group['profile']['windows'][:8]:
                print('GATE',strict,u['case'],[q['Type']for q in u['tasks']],flush=True)
        except RuntimeError as err:
            if not strict:raise
            result['groups']['True']=dict(error=str(err).splitlines()[0][:200])
            print('DETERMINISM',str(err).splitlines()[0],flush=True)
        finally:
            t.use_deterministic_algorithms(False)
    save(root/'gate.json',result)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
