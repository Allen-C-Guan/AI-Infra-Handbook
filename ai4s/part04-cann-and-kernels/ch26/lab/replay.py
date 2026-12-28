"""A stream-captured replay has fixed addresses. Separate static compute from production I/O."""
from fan import *

class Frozen:
    def __init__(self,fn,key,stream,x,h,wait):
        self.fn=fn;self.key=key;self.stream=stream
        self.x=x.clone();self.h=h.clone()
        self.dispatches=0
        wait()
        def invoke():
            self.dispatches+=1
            return self.fn(self.x,self.h)
        with t.npu.stream(stream):
            for _ in range(3):self.out=invoke()
            stream.synchronize()
            self.graph=t.npu.NPUGraph()
            with t.npu.graph(self.graph,stream=stream):
                self.out=invoke()
        wait()
    def play(self,x,h,version,owned=True):
        if version!=self.key:raise ValueError('recapture changed topology')
        for current,other in [(self.x,x),(self.h,h)]:
            if current.shape!=other.shape or current.device!=other.device or current.dtype!=other.dtype:
                raise ValueError('input outside capture')
        if t.npu.current_stream()!=self.stream:raise ValueError('caller must enter capture stream')
        self.x.copy_(x);self.h.copy_(h)
        self.graph.replay()
        return tuple(y.clone()for y in self.out)if owned else self.out
def main(root,dev,wait,seed):
    assert dev!='cpu'
    meta=open_fan(sys.argv[3])
    cases={}
    stream=t.npu.Stream()
    for copies in (1,512,2048):
        items=[]
        for i in [1,2]:
            data,gold=fill(dev,'skew',copies,i)
            items.append((data[0],data[2],gold))
        x,g,first=items[0];x2,g2,second=items[1]
        p=Plan(boundaries('skew'),4,5,True)
        methods={'split':wrap(p),'linear':wrap(Plan(p.ptr,5)),'fan':options(p.ptr,data[1])['fan'],
                 'matrix':native(data)['matrix'],'scatter':native(data)['scatter']}
        record={};jobs={};traces={}
        wait()
        for tag,fn in methods.items():
            def run(x,h,f=fn):return training(f,x.detach().requires_grad_(),h)
            f,cold=timed(lambda:Frozen(run,p.ptr,stream,x,g,wait),wait)
            try:f.play(x,g,tuple(boundaries('even')))
            except ValueError as e:refusal=str(e)
            else:raise AssertionError
            with t.npu.stream(stream):
                old=f.play(x,g,p.ptr,False);wait();verify(old,first)
                new=f.play(x2,g2,p.ptr,False);wait();verify(new,second)
                assert all(a.data_ptr()==b.data_ptr()for a,b in zip(old,new))
                # A borrowed reference has changed even though the first caller still holds it.
                assert not t.equal(old[0].cpu(),first[0])
                keep=f.play(x,g,p.ptr,True);next_=f.play(x2,g2,p.ptr,True);wait()
                verify(keep,first);verify(next_,second)
                assert not any(t._C._is_alias_of(a,b)for a,b in zip(keep,next_))
                assert f.dispatches==4
                def borrowed(f=f):
                    f.graph.replay()
                    return f.out
                def owned(f=f):return f.play(x2,g2,p.ptr,True)
                def fixed(f=f):return f.play(x2,g2,p.ptr,False)
                def eager(run=run):return run(x2,g2)
                ops=dict(eager=eager,owned=owned,copy_in=fixed,resident=borrowed)
                for r in ops.values():
                    output=r();wait();verify(output,second)
                stats=timing(ops,wait,seed+copies,23)
                assert f.dispatches==4
                record[tag]=dict(setup=cold,count=f.dispatches,aliases=True,refusal=refusal,
                    stale=[digest(a)for a in old],first=[digest(a)for a in keep],second=[digest(a)for a in next_],times=stats)
                if copies==512 and tag in ['split','matrix','fan']:
                    traces[tag+'_owned']=owned;traces[tag+'_resident']=borrowed
            print('replay',tag,copies,stats['median'],flush=True)
        with t.npu.stream(stream):
            if traces:record['events']=profile(traces,root/'trace',2,seed)
        cases[copies]=record
    return dict(library=meta,cases=cases)
if __name__=='__main__':serial(main)
