"""Contrast the observed Dynamo limit with a separate client LRU, same requests."""
from specimen import *
from torch._dynamo import config
from torch._dynamo.eval_frame import _debug_get_cache_entry_list
from collections import OrderedDict
def sequence(kind):
    seq=list(range(100))
    if kind=='sorted':seq.sort(key=lambda k:(SPEC[k]['nodes'],SPEC[k]['edges']))
    return seq*3 if kind=='cycle'else [k for k in seq for _ in range(3)]
def lru(seq,limit):
    # Exact shapes only, assumes entries can always be rematerialized on a miss.
    store=OrderedDict();miss=[]
    for pos,k in enumerate(seq):
        key=SPEC[k]['nodes'],SPEC[k]['edges']
        if key not in store:
            miss.append(pos)
            if len(store)>=limit:store.popitem(last=False)
        store[key]=True
        store.move_to_end(key)
    return miss
def record(xs,gold,seq,mode):
    t._dynamo.reset()
    history=[];entered=[];new=[]
    def backend(gm,ex):
        idx=len(new);new.append(len(history))
        def run(*args):
            out=gm.forward(*args);entered.append(idx)
            return out
        return run
    f=make(mode,backend,full=False)
    for k in seq:
        before=len(entered)
        y=call(f,mode,xs[k])
        compatible(y,gold[k])
        history.append(entered[-1] if before<len(entered)else None)
    return dict(received=new,entered=history,entries=len(_debug_get_cache_entry_list(padded if mode=='bucket'else work)))
def main(root,dest):
    t.set_num_threads(1)
    xs=inputs(root,100);gold=[reference(x)[0]for x in xs]
    z={}
    for name in ('cycle','clustered','sorted'):
        seq=sequence(name)
        d=z[name]=dict(indices=seq,limit=config.recompile_limit,lru={str(n):lru(seq,n) for n in (3,8,92)})
        for k in ('static','auto','bucket'):
            r=d[k]=record(xs,gold,seq,k)
            print(name,k,len(r['received']),r['entered'].count(None),len(d['lru']['8']),flush=True)
    dump(dest,z)
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2])
