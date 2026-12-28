"""Two small, deliberately dissimilar numerical contracts. Graphs only on the tested signature."""
from protocol import *
from resources import Plan
from contextlib import nullcontext
import numpy as np
import torch as t

def jobs(seed):
    return (Request('A','two-field','r1',(8.,0.),(0,1),4,seed),
            Request('B','two-field','r1',(3.,0.),(0,),1,seed,deadline=2,arrival=1))
def extra(seed):
    return Request('F','pair','local1',(1.,3.),(0,),2,seed,('trial','local'),derivative='input',span=.25)

def noise(r,k,frame):
    def draw(i):
        s=np.random.SeedSequence([r.seed,ord(k.rid),k.member,frame,i,0])
        return int(np.random.Generator(np.random.PCG64(s)).integers(-4,5))
    return (draw(0),draw(1))

def transition(buf,factor):
    x,v,u,z=buf.unbind(1)
    vn=(v+u+z)*factor
    return t.stack((x+vn,vn),dim=1)

class Fence:
    def __init__(self,l,role,stream):
        self.lease=l;self.role=role
        self.raw=t.npu.Event()if stream is not None else None
        self.recorded=False
    def record(self,stream):
        if self.recorded:raise RuntimeError('duplicate fence')
        if self.raw is not None:self.raw.record(stream)
        self.recorded=True
    def ready(self):return self.recorded and (self.raw is None or self.raw.query())
    def order(self,s):
        if not self.recorded:raise RuntimeError('missing record')
        if self.raw is not None:s.wait_event(self.raw)
    def finish(self):
        if not self.recorded:raise RuntimeError('missing record')
        if self.raw is not None:self.raw.synchronize()
        assert self.ready()

def region(s):return nullcontext()if s is None else t.npu.stream(s)
class Workspace:
    def __init__(self,p,dev,writer):
        self.plan=p;self.factor={'r1':.5,'r2':.25}[p.signature[1]]
        self.inp=t.zeros((p.rows,4,p.width),device=dev)
        self.graph=None;self.calls=0;self.runs=0
        if p.backend=='graph':
            for _ in range(3):self.out=self.body()
            writer.synchronize()
            self.graph=t.npu.NPUGraph()
            with t.npu.graph(self.graph,stream=writer):self.out=self.body()
            writer.synchronize()
    def body(self):
        self.calls+=1
        return transition(self.inp,self.factor)
    def launch(self,host,skip=False):
        if host.shape!=self.inp.shape or host.dtype!=self.inp.dtype:raise ValueError('bad stage')
        if skip:self.inp[:,:2].copy_(host[:,:2])
        else:self.inp.copy_(host)
        if self.graph is None:self.out=self.body()
        else:self.graph.replay()
        self.runs+=1
        return self.out

class Weather:
    schema='xv-noise'
    def __init__(self,dev,graph=False,width=1024):
        self.dev=dev;self.width=width;self.prefer=graph
        self.writer,self.reader=[t.npu.Stream()for _ in range(2)]if dev!='cpu'else (None,None)
        self.pool={};self.trace=[]
    def validate(self,r):
        if ((r.precision,r.derivative,r.outputs,r.span)!=('fp32','none',('field',),1.)
            or r.version not in ('r1','r2') or len(r.initial)!=2 or not all(map(math.isfinite,r.initial))):
            raise ValueError('weather contract')
    def draw(self,r,l):return noise(r,l.key,l.base+1)
    def plan(self,sig,n):
        ok=self.prefer and self.dev!='cpu' and sig[1]=='r1' and self.width==1024 and n in (1,2)
        return Plan(sig,n,'graph'if ok else 'eager',self.width)
    def workspace(self,p):
        if p.backend=='graph':
            if p!=self.plan(p.signature,p.rows):raise ValueError('unverified graph')
            if p not in self.pool:self.pool[p]=Workspace(p,self.dev,self.writer)
            return self.pool[p]
        return Workspace(p,self.dev,self.writer)
    def run(self,p,steps,log):
        live=[s for s in steps if s is not None]
        if len(steps)!=p.rows or any(s.plan!=p.signature for s in live):raise ValueError('incompatible')
        rows=[(*s.state.values,*s.random) if s else (0.,)*4 for s in steps]
        host=t.tensor(rows,dtype=t.float32).unsqueeze(2).expand(-1,-1,p.width).contiguous()
        made=[Fence(s.lease,'produced',self.writer)for s in live]
        last=[Fence(s.lease,'last-read',self.reader)for s in live]
        with t.no_grad(),region(self.writer):
            w=self.workspace(p)
            y=w.launch(host)
            for f in made:f.record(self.writer)
        with t.no_grad(),region(self.reader):
            for f in made:f.order(self.reader)
            private=y.clone()
            for f in last:f.record(self.reader)
        observed=[f.ready() for f in made+last] if log.on else None
        for f in last:f.finish()
        for f in made:assert f.ready()
        vals=private.cpu()
        if log.on:
            assert t.equal(vals,vals[:,:,:1].expand_as(vals))
            log.emit('copy',mode=p.backend,device=self.dev,rows=p.rows,live=len(live),before=observed,
                     after=[f.ready()for f in made+last],calls=w.calls,replays=w.runs if w.graph else 0,
                     streams=None if self.writer is None else [self.writer.npu_stream,self.reader.npu_stream])
        result=[]
        for i,s in enumerate(steps):
            if s is None:
                assert not vals[i].count_nonzero()
                continue
            x,v=vals[i,:,0].tolist()
            result.append((s,StepResult((x,v),1.,'accept',1.,(x,),made[len(result)],'fixed'),last[len(result)]))
        return result
    def bad(self,sig):
        p=self.plan(sig,2)
        with t.no_grad(),region(self.writer):
            w=self.workspace(p)
            x=t.tensor([[8.,0.,3.,3.],[8.,0.,0.,-1.]])[:,:,None].expand(2,-1,p.width).contiguous()
            y=t.tensor([[3.,0.,0.,0.],[11.,3.,-2.,0.]])[:,:,None].expand_as(x).contiguous()
            keep=w.launch(x)
            own=keep.clone()
            old=w.launch(y,True).clone()
            good=w.launch(y)
            show=lambda z:z[:,:,0].cpu().tolist()
            return dict(mode=p.backend,first=show(own),held=show(keep),stale=show(old),fresh=show(good),
                        reused=keep.data_ptr()==good.data_ptr(),calls=w.calls,runs=w.runs)

class Force:
    schema='endpoint-pair'
    def __init__(self,dev):self.dev=dev
    def validate(self,r):
        if ((r.version,r.precision,r.derivative,r.outputs)!=('local1','fp32','input',('trial','local'))
            or len(r.initial)!=2 or not all(map(math.isfinite,r.initial))):raise ValueError('no such derivative')
    def draw(self,r,l):return ()
    def plan(self,sig,n):return Plan(sig,n,'vjp',2)
    def run(self,p,steps,log):
        live=[s for s in steps if s]
        with t.inference_mode():
            raw=t.tensor([s.state.values for s in live],device=self.dev,dtype=t.float32)
            with t.inference_mode(False),t.enable_grad():
                x=raw.clone().requires_grad_(True)
                e=(x[:,1]-x[:,0]).square()
                f=-t.autograd.grad(e.sum(),x)[0]
                h=x.new_tensor([s.span for s in live])
                y=x.detach()+h[:,None]*f
                packed=t.cat([y,f,e.detach()[:,None]],1)
                done=[Fence(s.lease,'produced',t.npu.current_stream()if self.dev!='cpu'else None)for s in live]
                for f0 in done:f0.record(t.npu.current_stream()if self.dev!='cpu'else None)
                out=packed.cpu().tolist()
                for f0 in done:f0.finish()
        answers=[]
        for s,(a,b,u,v,en),e0 in zip(live,out,done):
            accepted=max(abs(u),abs(v))*s.span<=.5
            r=(StepResult((a,b),s.span,'accept',s.span,(a,b,u,v,en),e0,'within limit')if accepted
               else StepResult(s.state.values,0.,'reject',s.span/2,(),e0,'max displacement'))
            # A private host copy already exists. The host stamp is explicit.
            answers.append((s,r,immediate(s.lease,'last-read')))
        return answers
