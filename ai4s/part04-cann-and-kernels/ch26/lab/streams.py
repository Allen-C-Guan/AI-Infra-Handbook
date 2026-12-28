"""Distinguish submission order, device dependencies and allocation lifetime."""
from fan import *
def put(work,x,dev):
    with t.npu.stream(work):
        data=x.to(dev)
        ready=work.record_event()
    return data,ready
def stress(dev,wait,depth=12):
    producer=t.npu.current_stream();consumer=t.npu.Stream()
    op=wrap(Plan(boundaries('skew'),4,5,True))
    host=make('skew',128,5);gold=reference(host)[0]
    original=host[0]
    wait()
    # Wrong logical version, with an explicit dependency in each direction.
    # No unsynchronized write or cross-stream deallocation is used as a negative test.
    old,signal=put(producer,t.zeros_like(original),dev)
    with t.npu.stream(consumer):
        consumer.wait_event(signal)
        before=op(old);finished=consumer.record_event()
    producer.wait_event(finished)
    old.copy_(original)
    consumer.wait_stream(producer)
    with t.npu.stream(consumer):
        after=op(old);done=consumer.record_event()
    producer.wait_event(done)
    before.record_stream(producer);after.record_stream(producer)
    early=before.cpu();late=after.cpu()
    assert early.count_nonzero()==0 and t.equal(late,gold)
    results=[]
    for i in range(depth):
        host=make('skew',128,i+8)
        inp,evt=put(producer,host[0],dev)
        with t.npu.stream(consumer):
            consumer.wait_event(evt)
            y=op(inp)
            stop=consumer.record_event()
        # The custom bridge recorded the input on the consumer. The transfer was ordered above.
        stamp0=inp.data_ptr()
        del inp
        # Try to reuse the old producer's allocation before the consumer is host-synchronized.
        noise=t.full(host[0].shape,719.,device=dev)
        same=noise.data_ptr()==stamp0
        producer.wait_event(stop)
        y.record_stream(producer)
        copied=y+1.
        del y,noise
        target=reference(host)[0]+1
        assert t.equal(copied.cpu(),target)
        results.append(dict(i=i,alias=same,result=digest(copied)))
        del copied
    # Keep both results: the next launch must not alias the first one's storage.
    base=original.to(dev);a=op(base);b=op(-base)
    assert not t._C._is_alias_of(a,b)
    verify((a,b),(gold,-gold))
    return dict(before=digest(early),after=digest(late),gap=float((early-gold).abs().max()),tested=results,
        separate=True,stream_ids=[str(x.stream_id)for x in (producer,consumer)])

def main(root,dev,wait,seed):
    meta=load_bridge(sys.argv[3])
    detail=stress(dev,wait)
    data,gold=fill(dev,'skew',512)
    op=wrap(Plan(boundaries('skew'),4,5,True))
    main=t.npu.current_stream();other=t.npu.Stream()
    wait()
    def launch(st,debug,count):
        # One current stream for each measured sequence.
        with t.npu.stream(st):
            for _ in range(count):
                y=op(data[0])
                if debug:st.synchronize()
                z=y+1.
                if debug:st.synchronize()
            return z
    functions={f'{k}_{n}_{sync}':lambda s=stream,u=sync,c=n:launch(s,u,c)
        for k,stream in [('main',main),('worker',other)]for n in [1,16]for sync in [False,True]}
    for fn in functions.values():
        a=fn();wait();assert t.equal(a.cpu(),gold[0]+1)
    times=timing(functions,wait,seed,23)
    jobs={k:f for k,f in functions.items()if '_1_'in k}
    return dict(bridge=meta,stress=detail,env=os.environ.get('TASK_QUEUE_ENABLE','unset'),
                times=times,events=profile(jobs,root/'trace',3,seed))
if __name__=='__main__':serial(main)
