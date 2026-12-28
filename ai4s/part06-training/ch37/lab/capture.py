"""Capture one synthetic single-device step. A replay owns fixed buffers."""
from pair import *
class Plan:
    def __init__(self,raw,m,n,stream):
        self.stream=stream
        self.buffers=tuple(x.clone()for x in raw)
        self.m=m;self.n=n;self.count=0
        def call():
            self.count+=1
            return step(self.buffers,m,n)
        with t.npu.stream(stream):
            for _ in range(3):self.result=call()
            stream.synchronize()
            self.graph=t.npu.NPUGraph()
            with t.npu.graph(self.graph,stream=stream):self.result=call()
        stream.synchronize()
    def play(self,data,m,owned=True):
        if m!=self.m or any(q.shape!=y.shape or q.dtype!=y.dtype or q.device!=y.device for q,y in zip(data,self.buffers,strict=True)):
            raise ValueError('different length, layout or normalizer')
        if any(not v.is_contiguous()for v in data):raise ValueError('non-contiguous')
        if self.stream!=t.npu.current_stream():raise ValueError('wrong stream')
        for dest,x in zip(self.buffers,data,strict=True):dest.copy_(x)
        self.graph.replay()
        return tuple(x.clone()for x in self.result) if owned else self.result

def bench(dev,seed):
    sync=t.npu.synchronize if dev!='cpu'else lambda:None
    results={}
    for m,n in shapes():
        args=[prepare(0,1,make(m,n,seed+j),dev)for j in range(2)]
        controls=[oracle(m,seed+j)for j in range(2)]
        sync()
        def eager():return step(args[1],m,n)
        supplied=check(eager(),controls[1],0,1,m,n)
        base=dict(m=m,n=n,formula=work(m,n,1),check=supplied)
        jobs=dict(eager=eager)
        if dev!='cpu':
            stream=t.npu.Stream()
            sync()
            start=t.npu.memory_allocated()
            t.npu.reset_peak_memory_stats()
            val=eager();sync()
            base['eager_peak']=t.npu.max_memory_allocated()-start
            del val
            sync()
            start=t.npu.memory_allocated()
            t.npu.reset_peak_memory_stats()
            start_time=time.perf_counter_ns()
            with t.npu.stream(stream):g=Plan(args[0],m,n,stream)
            sync()
            base.update(setup_us=(time.perf_counter_ns()-start_time)/1e3,
               setup_peak=t.npu.max_memory_allocated()-start,held=t.npu.memory_allocated()-start)
            with t.npu.stream(stream):
                old=g.play(args[0],m,False);sync()
                base['initial']=check(old,controls[0],0,1,m,n)
                ta=g.play(args[1],m,False);sync()
                base['changed']=check(ta,controls[1],0,1,m,n)
                base['alias']=all(u.data_ptr()==v.data_ptr()for u,v in zip(ta,old))
                assert base['alias']and stamp(old[0])==base['changed']['checked'][0]!=base['initial']['checked'][0]
                before=g.play(args[0],m)
                after=g.play(args[1],m);sync()
                check(before,controls[0],0,1,m,n)
                check(after,controls[1],0,1,m,n)
                assert all(u.data_ptr()!=v.data_ptr()for u,v in zip(before,after))
                del ta,before,after,old
                try:g.play(args[0],m-1)
                except ValueError as e:base['refused']=str(e)
                else:raise AssertionError('stale denominator')
                def resident():
                    g.graph.replay();return g.result
                jobs.update(resident=resident,copy_in=lambda:g.play(args[1],m,False),owned=lambda:g.play(args[1],m,True))
                for fn in jobs.values():check(fn(),controls[1],0,1,m,n)
                base['timing']=timing(jobs,dev,seed+n,sync,count=23)
                base['calls']=g.count;assert g.count==4
            sync();del g
        else:base['timing']=timing(jobs,dev,seed+n,sync,count=13)
        results[f'{m}/{n}']=base
    return results
if __name__=='__main__':
    dev='cpu'
    if '--npu'in sys.argv:
        import torch_npu
        t.npu.set_device(0);dev='npu:0';t.npu.matmul.allow_hf32=False
    save(sys.argv[1],bench(dev,int(sys.argv[2])))
