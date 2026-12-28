"""Batch actual rows. The only dynamic state is a map from Key to a private bank row."""
from dispatch import *
import torch as t
import numpy as np
import time,random,hashlib
now=time.perf_counter_ns
def noise(seed,m,frame):
    seq=np.random.SeedSequence([seed,*map(ord,m.key.request),m.key.member,frame])
    return int(np.random.Generator(np.random.PCG64(seq)).integers(1,17))
def advance(x,d,s,mask,calls):
    for _ in range(calls):x=x*.5+d*s
    return t.where(mask,x,0.)
def scalar(m):
    return m.scale*(2 if m.version=='v2'else 1)
def tag(k,f):return k+'/'+str(f)
def stamp(y):
    return dict(shape=list(y.shape),sha=hashlib.sha256(y.tobytes()).hexdigest(),left=y[:,0].tolist())

class Fields:
    def __init__(self,source,seed,tile,dev):
        self.tile=tile;self.dev=dev;self.source=source
        self.sync=t.npu.synchronize if dev!='cpu'else lambda:None
        self.bank=t.zeros((64,8,tile),device=dev,dtype=t.float32)
        self.zero=t.zeros((8,tile),device=dev)
        self.idx={};self.ref={};self.table={};self.seed=seed
        self.orig=[]
        for j,(k,m)in enumerate(source.items()):
            self.orig.append(k)
            index=len(self.idx)
            x=np.broadcast_to(np.arange(m.width,dtype=np.float32)[:,None]+8+j,(m.width,tile)).copy()
            self.bank[index,:m.width].copy_(t.from_numpy(x))
            self.idx[tag(k,0)]=index
            x=x.astype('float64')
            for n in range(1,m.steps+1):
                q=tag(k,n);self.idx[q]=len(self.idx)
                z=noise(seed,m,n)
                self.table[q]=(m.width,scalar(m),z)
                # Independent closed-form CPU reference for all active columns.
                a=2.**(-m.calls)
                x=x*a+(2-2*a)*scalar(m)*z
                out=np.zeros((8,tile),np.float32)
                out[:m.width]=x
                self.ref[q]=out
        self.axis=t.arange(8,device=dev,dtype=t.int32)[None,:,None]
        self.sync()
    def step(self,batch,w,lengths,variant=None,prev=None,diagnostic=False):
        # A dense staging area is rebuilt on every call. All archived outputs have their own row.
        cols=[];desc=[];dest=[];names=[]
        for i,k in enumerate(batch):
            if not k:
                cols.append(self.zero[:w]);desc.append((0,0,0));dest.append(None);names.append(None)
                continue
            f=lengths[k]+1
            q=tag(k,f)
            cols.append(self.bank[self.idx[tag(k,f-1)],:w])
            width,s,z=self.table[q]
            if variant=='scale'and i>0:s=desc[0][1]
            if prev and i<len(prev) and prev[i] and prev[i]!=k:
                other=self.source[prev[i]]
                if variant=='mask':width=other.width
                if variant=='draw':z=noise(self.seed,other,f)
            desc.append((width,s,z));dest.append(self.idx[q]);names.append(q)
        calls=self.source[next(k for k in batch if k)].calls
        x=t.stack(cols)
        args=t.tensor(desc,dtype=t.float32,device=self.dev)
        mask=self.axis[:,:w]<args[:,0,None,None]
        delta=args[:,2,None,None]
        scale=args[:,1,None,None]
        if diagnostic:self.sync();packed=now()
        y=advance(x,delta,scale,mask,calls)
        if diagnostic:self.sync();computed=now()
        for j,addr in enumerate(dest):
            if addr is not None:self.bank[addr,:w].copy_(y[j])
        if diagnostic:
            self.sync()
            return [packed,computed,now(),names,desc]
    def check(self,expect=True):
        snapshots={};diff={}
        bank=self.bank.cpu().numpy()
        for q,x in self.ref.items():
            y=bank[self.idx[q]]
            if not np.array_equal(x,y):diff[q]=float(np.max(np.abs(x-y)))
            snapshots[q]=stamp(y)
        if expect:assert not diff,diff
        return snapshots,diff

def source_of(d):
    z={}
    for k,v in d['source'].items():
        if v['key']['request'] in d['rejected']:continue
        attrs=dict(v);attrs['key']=Key(**attrs['key'])
        z[k]=Member(**attrs)
    return z
def scripted(field,trace,variant=None,detail=False):
    previous=[];done={k:0 for k in field.source};parts=[]
    for row in trace['batches']:
        plan=row['plan']
        if detail:field.sync();a=now()
        rec=field.step(plan,row['width'],done,variant,previous,detail)
        if detail:
            b,c,z,names,desc=rec
            parts.append([(b-a)/1e3,(c-b)/1e3,(z-c)/1e3,names,desc])
        for k,f in row['frames']:
            done[k]+=1;assert f==done[k]
        previous=plan
    assert all(n==field.source[k].steps for k,n in done.items())
    return parts

def full_check(traces,dev,seed):
    out={}
    for name,cases in traces.items():
        first=None;answer={}
        for policy,trace in cases.items():
            fields=Fields(source_of(trace),seed,8,dev)
            scripted(fields,trace)
            snapshots,errors=fields.check()
            if first is None:first=snapshots
            assert snapshots==first
            if name in ('short','reverse')and policy=='fill':
                for variant in ('mask','draw','scale'):
                    obj=Fields(source_of(trace),seed,8,dev)
                    scripted(obj,trace,variant)
                    answer[variant]=obj.check(False)[1]
            del fields
        out[name]=dict(values=first,bad=answer)
    return out
def fixed_cost(traces,dev,seed,tile):
    result={}
    for name in ('two','short','bucket','steady'):
        cases=traces[name]
        field=Fields(source_of(cases['fixed']),seed,tile,dev)
        def measure(k):
            field.sync()
            if dev!='cpu':
                base=t.npu.memory_allocated();t.npu.reset_peak_memory_stats()
            a=now();scripted(field,cases[k]);b=now()
            field.sync();c=now()
            peak=t.npu.max_memory_allocated()-base if dev!='cpu'else None
            field.check()
            return [(b-a)/1e3,(c-a)/1e3,peak]
        rng=random.Random(seed+tile+len(name))
        keys=policies[:];rng.shuffle(keys)
        first={k:measure(k)for k in keys}
        order=[];samples={k:[]for k in keys};probes={}
        for i in range(-2,15):
            rng.shuffle(keys)
            if i>=0:order.append(keys[:])
            for k in keys:
                z=measure(k)
                if i>=0:samples[k].append(z)
        for k in policies:
            probes[k]=scripted(field,cases[k],detail=True);field.check()
        result[name]=dict(tile=tile,first=first,samples=samples,order=order,warm=2,probes=probes)
    return result


def live(traces,dev,seed,tile,unit=1000000,reps=9):
    field=Fields(source_of(traces['two']['fixed']),seed,tile,dev)
    def once(policy):
        q=Queue(mixed(),policy,unit=unit)
        steps={k:0 for k in field.source}
        field.sync();start=now()
        while q.active:
            target=q.ready_time()
            gap=target-(now()-start)
            if gap>0:time.sleep(gap/1e9)
            instant=now()-start
            if instant<target:continue
            batch,w=q.choose(instant)
            begin=now()-start
            field.step(batch,w,steps)
            returned=now()-start
            field.sync();end=now()-start
            for k in batch:
                if k:steps[k]+=1
            q.record(batch,w,begin,end,[instant,returned])
        z=q.report()
        z['closed']=now()-start
        field.check()
        return z
    rng=random.Random(seed+unit);order=[];out={k:[]for k in policies}
    keys=policies[:];rng.shuffle(keys)
    first={k:once(k)for k in keys}
    for i in range(-2,reps):
        rng.shuffle(keys)
        if i>=0:order.append(keys[:])
        for k in keys:
            record=once(k)
            if i>=0:out[k].append(record)
    return dict(tile=tile,unit=unit,order=order,warm=2,samples=out,first=first)
