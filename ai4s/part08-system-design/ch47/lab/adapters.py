"""Workers have no database handle. They may propose, never confirm."""
from requests47 import *
import torch as t
from contextlib import nullcontext
from collections import OrderedDict,Counter
from time import perf_counter_ns as now
from threading import get_ident

class Port:
    def __init__(self,k):
        self.schema={'two-field':'xv','weather':'ring','mesh':'directed','force':'pair','adaptive':'scalar'}[k]
    def validate(self,r):
        dimensions={'two-field':(2,('r1',),1.),'weather':(N,('w1','w2'),1.),'mesh':(N,('m1',),.25),
                    'force':(4,('e1',),.125),'adaptive':(1,('a1',),1.)}
        count,versions,dt=dimensions[r.model]
        if (r.version not in versions or r.span!=dt or r.precision!='fp32' or len(r.initial)!=count
                or not all(map(math.isfinite,r.initial)) or r.seed<0):raise ValueError('model contract')
        if (r.derivative,r.outputs)!=(('input',('energy','force'))if r.model=='force'else ('none',('field',))):
            raise ValueError('unsupported derivative or product')
        if r.model=='mesh' and (r.rid not in 'CD'or r.frames>3):raise ValueError('no mesh versions')
        if r.model=='adaptive' and (r.initial!=(1.,) or r.frames!=2):raise ValueError('adaptive envelope')
def catalog_ports():return {k:Port(k)for k in ('weather','mesh','two-field','force','adaptive')}
class Limited:
    """Charge only logical payloads. Evicted immutable values may live in a private submission."""
    def __init__(self,limit):
        self.limit=limit;self.bytes=0;self.live=OrderedDict();self.count=Counter();self.peak=0
    def take(self,k,size,build):
        if k in self.live:
            self.count['hit']+=1;self.live.move_to_end(k)
            return self.live[k][0]
        obj=build();self.count['miss']+=1
        if size>self.limit:
            self.count['bypass']+=1
            return obj
        while self.bytes+size>self.limit:
            _,(_,old)=self.live.popitem(last=False);self.bytes-=old;self.count['evict']+=1
        self.live[k]=(obj,size);self.bytes+=size
        assert self.bytes==sum(n for _,n in self.live.values())<=self.limit
        self.peak=max(self.peak,self.bytes)
        return obj
    def info(self):return dict(self.count,limit=self.limit,current=self.bytes,peak=self.peak)
class Inputs:
    def __init__(self,stale=''):
        self.cache={k:Limited(v)for k,v in dict(geometry=128,neighbor=128,history=32).items()}
        self.stale=stale
    def read(self,r,l):
        i=l.base+1;k=l.key
        draw_key=(r.seed,k,i,'pcg64-0')
        if self.stale=='slot':draw_key=(r.seed,l.slot,i)
        z=self.cache['history'].take(draw_key,8,lambda:draw(r,k,i))
        if r.model!='mesh':return z,(),()
        g,h=labels(r,i)
        a=self.cache['geometry'].take((N,0 if self.stale=='geometry'else g),N*4,lambda:arrays(g,h)[0])
        b=self.cache['neighbor'].take((N,0 if self.stale=='neighbor'else h),N*8,lambda:arrays(g,h)[1])
        return z,(a,b),(g,h)
    def stats(self):return {k:c.info()for k,c in self.cache.items()}

def forecast(x,f=.125):
    # Packed columns: state, member perturbation 0, member perturbation 1.
    z=x[:,:N];a=x[:,N:N+1];b=x[:,N+1:N+2]
    left=t.cat((z[:,-1:],z[:,:-1]),1);right=t.cat((z[:,1:],z[:,:1]),1)
    h1=t.relu(left-z+a/32);h2=t.relu(z-right+b/32)
    return z+f*(h1-h2)
def dynamics(k,v,x):
    if k=='weather':return forecast(x,.125 if v=='w1'else .0625)
    if k=='two-field':
        a,b,c,d=x.unbind(1)
        v=(b+c+d)*.5
        return t.stack((a+v,v),1)
    if k=='mesh':
        z,g,index=x.split(N,1)
        d=z.gather(1,index.long())-z
        return z+.25*g*(t.relu(d)-.5*t.relu(-d))
    if k=='force':
        with t.inference_mode(False),t.enable_grad():
            z=x[:,:4].clone().requires_grad_(True)
            d=z[:,1::2]-z[:,0::2]
            energy=(.5*d.square()+t.relu(d-1).square()/16).sum(1)
            f=-t.autograd.grad(energy.sum(),z)[0]
            return t.cat((z.detach()+f*.125,energy.detach()[:,None],f),1)
    if k=='adaptive':
        y,a,dt=x.unbind(1)
        d=a/32-y
        predictor=y+dt*d
        high=y+.5*dt*(d+(a/32-predictor))
        return t.stack([high,(high-predictor).abs()],1)
    raise ValueError(k)
WIDTH={'weather':N+2,'mesh':3*N,'two-field':4,'force':4,'adaptive':3}
def pack(steps,aux,k):
    def row(i,s):
        if not s:return (0.,)*WIDTH[k]
        x=s.state.values
        if k=='force':return x
        if k=='mesh':return (*x,*aux[i][0],*aux[i][1])
        if k=='adaptive':return (*x,s.random[0],s.span)
        return x+s.random
    return t.tensor([row(i,s)for i,s in enumerate(steps)],dtype=t.float32)
def unpack(s,row,event):
    k=s.plan[0];x=out=tuple(row)
    if k=='two-field':out=x[:1]
    if k=='force':x,out=x[:4],x[4:]
    if k=='adaptive':
        if row[1]>.2:
            return StepResult(s.state.values,0.,'reject',s.span*.5,(),event,'error estimate')
        x=out=x[:1]
    return StepResult(x,s.span,'accept',s.span,out,event,'within contract')
def eligible(sig,n,fast):
    k,v,_,d,_=sig
    if not fast:return 'direct requested'
    if d!='none':return 'local autograd'
    if (k,v)!=('weather','w1'):return 'unverified program'
    if n!=2:return 'shape'
    return 'approved'
class Fence:
    def __init__(self,lease,role,stream):
        self.lease=lease;self.role=role
        self.e=None if stream is None else t.npu.Event()
        if self.e is not None:self.e.record(stream)
    def ready(self):return self.e is None or self.e.query()
    def order(self,s):
        if self.e is not None:s.wait_event(self.e)
    def finish(self):
        if self.e is not None:self.e.synchronize()
        assert self.ready()
def region(s):return t.npu.stream(s)if s is not None else nullcontext()
class Program:
    def __init__(self,dev,fast,stream):
        self.buf=t.empty((2,N+2),device=dev,dtype=t.float32)
        self.buf.zero_()
        self.uses=0;self.calls=0;self.replays=0;self.mode='direct'
        self.graph=None;self.fn=forecast
        if fast and dev=='cpu':
            self.mode='inductor'
            self.fn=t.compile(forecast,backend='inductor',fullgraph=True,dynamic=False)
        if fast and dev!='cpu':
            self.mode='graph'
            for _ in range(3):self.body()
            stream.synchronize()
            self.graph=t.npu.NPUGraph()
            with t.npu.graph(self.graph,stream=stream):self.y=self.body()
            stream.synchronize()
    def body(self):
        self.calls+=1
        return self.fn(self.buf)
    def invoke(self,src):
        self.uses+=1;self.buf.copy_(src)
        if self.graph is None:return self.body()
        self.graph.replay();self.replays+=1
        return self.y
class Engine:
    """One owner thread. Two equal input stages for the direct and accelerated w1 plans."""
    def __init__(self,dev,limit=288):
        self.dev=dev;self.owner=get_ident();self.writer=self.reader=None
        if dev!='cpu':
            t.npu.set_device(0)
            self.writer=t.npu.Stream();self.reader=t.npu.Stream()
        self.pool=Limited(limit)
    def calculate(self,steps,aux,fast):
        assert get_ident()==self.owner
        live=[s for s in steps if s];sig=live[0].plan;k,v=sig[:2]
        if any(s.plan!=sig for s in live):raise ValueError('mixed operations')
        reason=eligible(sig,len(steps),fast)
        host=pack(steps,aux,k)
        w=None
        with t.inference_mode(),region(self.writer):
            if (k,v,len(steps))==('weather','w1',2):
                use=reason=='approved'
                w=self.pool.take((sig,2,self.dev,use),host.nbytes,lambda:Program(self.dev,use,self.writer))
                y=w.invoke(host)
            else:y=dynamics(k,v,host.to(self.dev))
            done=[Fence(s.lease,'produced',self.writer)for s in live]
        with t.inference_mode(),region(self.reader):
            for e in done:e.order(self.reader)
            private=y.clone()
            last=[Fence(s.lease,'last-read',self.reader)for s in live]
            early=[e.ready()for e in done+last]
            for e in last:e.finish()
            assert all(e.ready()for e in done)
            values=private.cpu().tolist()
        meta=dict(mode=w.mode if w else 'direct',reason=reason,bytes=host.nbytes,copy=private.nbytes,
                  early=early,after=[e.ready()for e in done+last],uses=w.uses if w else 0,
                  calls=w.calls if w else 1,replays=w.replays if w else 0,
                  streams=None if self.reader is None else [self.writer.npu_stream,self.reader.npu_stream])
        rows=[row for s,row in zip(steps,values,strict=True)if s]
        return [(s,envelope(s,unpack(s,r,m)),e)for s,r,m,e in zip(live,rows,done,last,strict=True)],meta
    def memory(self,reset):
        if self.writer is None:return None
        t.npu.synchronize()
        if reset:t.npu.reset_peak_memory_stats()
        return [t.npu.memory_allocated(),t.npu.max_memory_allocated(),t.npu.memory_reserved()]
