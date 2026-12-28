"""Two disjoint subgroups of four workers. The consumer may run on another stream."""
from world import *
import inspect
def run(r,n,dev,p,seed,sync):
    assert n==4
    all_groups=[(0,2),(1,3)]
    groups=[dist.new_group(list(g))for g in all_groups]
    owners=all_groups[r%2]
    group=groups[r%2]
    local=dist.get_rank(group)
    peer=owners[1-local]
    assert dist.get_group_rank(group,peer)==1-local
    fn=dist.batch_isend_irecv
    source=Path(inspect.getsourcefile(fn))
    rows=[]
    stream=None if dev=='cpu' else t.npu.Stream()
    dist.barrier(group=group)
    for size in (1,2,32,8192,262144):
        # Unequal counts in opposite directions, equal at the two ends of each direction.
        count=size+local
        other=size+(1-local)
        x=t.arange(count,device=dev,dtype=t.float32)+10*r
        out=x.new_full((other,),-1)
        ops=[dist.P2POp(dist.isend,x,peer,group),
             dist.P2POp(dist.irecv,out,group=group,group_peer=1-local)]
        assert all((z.peer,z.group_peer)==(peer,1-local)for z in ops)
        waits=fn(ops if not local else ops[::-1])
        def consume():
            for w in waits:w.wait()
            return out*2
        if stream is None:
            y=consume()
        else:
            default=t.npu.current_stream()
            stream.wait_stream(default)
            with t.npu.stream(stream):
                y=consume()
            default.wait_stream(stream)
        z=y+r
        sync()
        assert t.equal(z.cpu(),(t.arange(other)+10*peer)*2+r)
        rows.append(dict(size=size,send=count,received=other,work=len(waits),first=z[:3].tolist(),
            stream=None if stream is None else [default.stream_id,stream.stream_id]))
    return dict(group=owners,me=local,peer=peer,peer_in_group=1-local,tests=rows,
        function=fn.__name__,module=fn.__module__,line=inspect.getsourcelines(fn)[1],file_hash=sha(source.read_bytes()))
if __name__=='__main__':trial(run)
