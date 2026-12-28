"""Controlled host diagnostics. No invalid data collective is needed for the timeout case."""
from world import *
from contract import variations,verify
def run(i,n,dev,p,seed,sync):
    assert dev=='cpu'
    backend=type(dist.group.WORLD._get_backend(t.device('cpu'))).__name__
    if 'delay'in sys.argv:
        if i==3:
            time.sleep(2.5)
            return dict(omitted=True,backend=backend)
        start=time.monotonic()
        try:
            dist.monitored_barrier(timeout=dt.timedelta(milliseconds=800),wait_all_ranks=True)
        except RuntimeError as exc:
            return dict(message=str(exc),elapsed=time.monotonic()-start,omitted=False,backend=backend)
        return dict(omitted=False,elapsed=time.monotonic()-start,backend=backend)
    assert dist.get_debug_level()==dist.DebugLevel.DETAIL and 'Wrapper'in backend
    communicator=dist.new_group(list(range(n)),backend='gloo')if 'isolate'in sys.argv else None
    results={}
    for k,group in variations():
        gathered=[None]*n
        # All peers are this program in a private group.
        dist.all_gather_object(gathered,group[i],group=communicator)
        results[k]=verify(gathered)
    x=t.arange(16,dtype=t.float32)+100*(i+1)
    z=[x,10*x+7]
    if i==1:z.reverse()
    heads=[]
    for v in z:
        y=v.clone();dist.all_reduce(y)
        heads.append(float(y[0]))
    assert heads==[2807,8221]
    sequence=dist.group.WORLD._get_sequence_number_for_group()
    try:
        dist.all_reduce(x.view(4,4)if i==3 else x)
    except RuntimeError as e:
        return dict(backend=backend,validation=results,received=heads,sequence=sequence,message=str(e))
    raise AssertionError('expected Gloo debug shape diagnostic')

if __name__=='__main__':trial(run)
