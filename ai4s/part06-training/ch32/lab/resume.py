"""A sampler cursor can run far ahead of work committed to the optimizer."""
from pipeline import *
def fingerprint(items):
    return digest(json.dumps([identity(k)for k in items],separators=(',',':')).encode())
def run(folder,seed):
    torch.set_num_threads(1);os.sched_setaffinity(0,{pool[0]})
    listing=manifest(seed)
    stats=[coefficient(k)for k in listing]
    want=evolve(stats,list(range(len(listing))))
    def read(start=0,limit=None,initial=.85,order=True,pause=False):
        data=Reader(folder,listing,'patch','plain',pause)
        req=Tickets(len(listing),start)
        stream=loader(data,req,2,3,ordered=order)
        try:return epoch(data,req,stream,2,stop=limit,initial=initial,retain=True)
        finally:shutdown(stream,data)
    original=read()
    audit(original,want)
    prefix=read(limit=5)
    consumed=len(prefix['indices']);issued=prefix['issued'][-1][1]
    assert issued>consumed and consumed%batch==0
    snap=dict(seed=seed,epoch=0,next_position=consumed,key_sha=fingerprint(listing),
              training_stats=[COUNT,MU,SD],state=prefix['values'][-1][0],batch=batch)
    # Serialize and deserialize. The resumed loader has new processes and no old queues.
    snap=json.loads(json.dumps(snap))
    again=manifest(snap['seed'])
    assert snap['key_sha']==fingerprint(again)
    assert fingerprint(again[::-1])!=snap['key_sha']
    good=read(snap['next_position'],initial=snap['state'])
    wrong=read(issued,initial=snap['state'])
    assert prefix['indices']+good['indices']==original['indices']
    assert prefix['values']+good['values']==original['values']
    absent=sorted(set(original['indices'])-set(prefix['indices']+wrong['indices']))
    assert absent==list(range(consumed,issued))
    ordered=read(pause=True)
    completion=read(order=False,pause=True)
    assert ordered['values']==original['values']
    assert sorted(completion['indices'])==original['indices']
    return dict(seed=seed,count=len(listing),state=snap,absent=absent,issued=issued,
        first_missing=identity(listing[absent[0]]),reference=original,head=prefix,tail=good,
        skipped=wrong,ordered=ordered,arrival=completion)
if __name__=='__main__':save(sys.argv[3],run(sys.argv[1],int(sys.argv[2])))
