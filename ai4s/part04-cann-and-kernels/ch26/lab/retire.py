"""Test delayed reuse without writing through any possibly shared address."""
from trials import *

def main(root,dev,wait,seed):
    meta=load_bridge(sys.argv[3])
    a=make('skew',128)
    want=reference(a)[0]
    source=a[0].to(dev)
    op=wrap(Plan(boundaries('skew'),4,5,True))
    base=t.npu.current_stream()
    work=t.npu.Stream()
    # Keep this independent payload in its own storage. Values are bounded over all repetitions.
    m=t.eye(1536,dtype=t.float32,device=dev)
    wait()
    with t.npu.stream(work):
        y=op(source)
        m2=m@m
        wait()
    verify(y,(want,));del y
    records=[]
    for j in [0,24,0,32,0,40]:
        x=source.clone()
        start=x.data_ptr()
        start_event=base.record_event()
        with t.npu.stream(work):
            work.wait_event(start_event)
            for _ in range(j):m2=m2@m
            before_use=work.record_event()
            y=op(x)
            done=work.record_event()
        # Drop the last Python reference. Do not infer completion just from reference count.
        del x
        candidate=t.empty_like(source)
        same=start==candidate.data_ptr()
        status=[before_use.query(),done.query()]
        # No write to the candidate. A not-yet-started reader must retain its input allocation.
        assert not (not status[0] and same)
        base.wait_event(done)
        y.record_stream(base)
        verify(y,(want,))
        wait()
        later=[t.empty_like(source)for _ in range(8)]
        records.append(dict(repetitions=j,same=same,event=status,
            later=any(v.data_ptr()==start for v in later),answer=digest(y)))
        del candidate,y,later
    print('retire',[(v['repetitions'],v['same'],v['event'],v['later'])for v in records],flush=True)
    return dict(library=meta,records=records)
if __name__=='__main__':serial(main)
