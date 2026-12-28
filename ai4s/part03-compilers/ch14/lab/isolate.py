"""Does the allocator signature require an entire training step? Inference-only matched controls."""
from subject import *
from extension import installed,setup
def expand(n):return t.repeat_interleave(n,output_size=3)
def read(dy,i):return dy.index_select(0,i)
def rebuild(dy,n):return read(dy,expand(n))
def same(n):return n.clone()
def measure(op,args,expected):
    t.npu.synchronize()
    t.npu.reset_peak_memory_stats()
    base=t.npu.memory_allocated()
    y=op(*args)
    t.npu.synchronize()
    live=t.npu.memory_allocated();peak=t.npu.max_memory_allocated()
    stats=t.npu.memory_stats()
    assert y.cpu().equal(expected)
    return dict(base=base,peak_delta=peak-base,live_delta=live-base,
        small=stats.get('allocated_bytes.small_pool.peak'),large=stats.get('allocated_bytes.large_pool.peak'),
        answer=y.cpu().tolist())
def test(path):
    air=setup()
    host=[]
    for k in ('tail','last'):
        x,i,n=fixture(k)
        check(x,i,n,4)
        ref=reference(x,i,n)
        host.append((2*t.tensor(ref['y']),i,n,t.tensor(ref['dx'])))
    out={}
    with installed(4,3):
        for fn in (read,same,expand,rebuild):
            for mode in ('eager','ge'):
                t._dynamo.reset()
                op=fn if mode=='eager'else t.compile(fn,backend=air.get_npu_backend(),fullgraph=True,dynamic=False)
                tag=fn.__name__+'-'+mode
                runs=out[tag]=[]
                for dy,i,n,dx in host:
                    inp={read:(dy,i),same:(n,),expand:(n,),rebuild:(dy,n)}[fn]
                    expected={read:dx,same:n,expand:i,rebuild:dx}[fn]
                    args=tuple(v.to('npu:0') for v in inp)
                    for _ in range(2):assert op(*args).cpu().equal(expected)
                    runs.append([measure(op,args,expected) for _ in range(4)])
                print('OBS',tag,[z['peak_delta'] for z in runs[0]],flush=True)
    dump(path,out)
if __name__=='__main__':test(sys.argv[1])
