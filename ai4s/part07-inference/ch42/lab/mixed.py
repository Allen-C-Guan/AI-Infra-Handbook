"""One queue, a slow adaptive item and six value/force/initial requests arriving together."""
from time import perf_counter_ns as now
import random,math
from service import t,Request,execute,inputs,energy,aslist
from controller import Driver

class ValuePlan:
    def __init__(self,args):
        x,w,edge=args
        self.stream=t.npu.current_stream()
        self.static=(x.clone(),w.clone(),tuple(v.clone()for v in edge))
        self.calls=0
        def forward():
            self.calls+=1
            return energy(*self.static)
        with t.inference_mode():
            for j in range(3):self.out=forward()
            self.stream.synchronize()
            self.g=t.npu.NPUGraph()
            with t.npu.graph(self.g,stream=self.stream):self.out=forward()
        self.stream.synchronize()
    def __call__(self,args):
        if self.stream!=t.npu.current_stream():raise ValueError('stream')
        x,w,edge=args
        if x.shape!=self.static[0].shape:raise ValueError('shape')
        for q,z in zip((x,w,*edge),(*self.static[:2],*self.static[2]),strict=True):z.copy_(q)
        self.g.replay()
        return self.out.clone(),None

def graph_test(dev):
    if dev=='cpu':return dict(enabled=False)
    args=[inputs(dev,32,k)for k in [0,2]]
    t.npu.synchronize()
    with t.npu.stream(t.npu.Stream()):
        a=now();p=ValuePlan(args[0]);built=now()-a
        answers=[]
        for src in args:
            v,_=execute(Request('value',replay=True),src,p)
            answers.append(v)
        try:execute(Request('value',replay=True),inputs(dev,4),p)
        except ValueError as exc:assert str(exc)=='shape'
        else:raise AssertionError()
        t.npu.synchronize()
        observed=[x[0].item()for x in answers]
        assert observed==[4,16]and p.calls==4
        return dict(enabled=True,build_ns=built,outputs=observed,calls=p.calls,held=bool(answers[0].data_ptr()!=p.out.data_ptr()))

def workload(dev,seed):
    sync=t.npu.synchronize if dev!='cpu'else lambda:None
    n=32
    requests=[Request('value'),Request('force'),Request('initial',3)]*2
    changes=[0,0,0,2,2,2]
    ins=[inputs(dev,n,x)for x in changes]
    sync()
    def run(rate,mode):
        sync()
        if dev!='cpu':
            start_mem=t.npu.memory_allocated()
            t.npu.reset_peak_memory_stats()
        results=[];timeline=[]
        a=now()
        d=Driver(dev,rate)
        while True:
            status=d.one()
            if d.state.time>=1 or mode=='yield':break
        sync()
        timeline.append(['solver',d.attempt,d.state.version,(now()-a)/1e3])
        if d.state.time>=1:complete=timeline[-1][-1]
        for request,args in zip(requests,ins,strict=True):
            with t.inference_mode():
                results.append(execute(request,args))
            sync()
            timeline.append([request.output,d.attempt,d.state.version,(now()-a)/1e3])
        if d.state.time<1:
            d.run()
            sync()
            complete=(now()-a)/1e3
            timeline.append(['solver',d.attempt,d.state.version,complete])
        end=(now()-a)/1e3
        mem=t.npu.max_memory_allocated()-start_mem if dev!='cpu'else None
        for j,(y,g)in enumerate(results):
            gap=changes[j]+2.
            q=requests[j]
            expected=gap**2/(4**q.steps)
            assert y.shape==(n,)and t.equal(y,t.full_like(y,expected))
            if q.output=='value':assert g is None
            else:
                u=2*gap*(-1/4**q.steps if q.output=='initial'else 1.)
                ref=t.tensor([[u,-u]],device=dev).repeat(n,1)
                assert t.equal(g,ref)
            assert not y.requires_grad
            assert g is None or not g.requires_grad
        final=d.state.value.item()
        assert abs(final-(.78125 if rate==.25 else .625**16))<1e-7
        vals=[[v[0].item(),None if g is None else aslist(g[0])]for v,g in results]
        del results,d,y,g,ref
        sync()
        remaining=t.npu.memory_allocated()-start_mem if dev!="cpu"else None
        return dict(events=timeline,solver=complete,values=vals,finish=end,peak=mem,remaining=remaining,terminal=final)
    labels=[('easy',.25,'block'),('hard',8.,'block'),('yield',8.,'yield')]
    rng=random.Random(seed)
    rng.shuffle(labels)
    first={k:run(r,m)for k,r,m in labels}
    samples={k:[]for k,r,m in labels};order=[]
    for i in range(-2,13):
        rng.shuffle(labels)
        if i>=0:order.append([k for k,r,m in labels])
        for k,r,m in labels:
            q=run(r,m)
            if i>=0:samples[k].append(q)
    return dict(order=order,first=first,warm=2,samples=samples,n=n)
