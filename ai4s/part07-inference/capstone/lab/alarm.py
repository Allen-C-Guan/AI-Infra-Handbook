"""Synthetic eight-step recurrence. Locate and preserve the first accepted frame for each row."""
import torch as t
import hashlib
from time import perf_counter_ns as clock

def sha(x):return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()
def inputs(n,seed,dev):
    rand=t.Generator().manual_seed(seed)
    # A deterministic envelope makes the first threshold events auditable irrespective of n and seed.
    envelope=[[1,4,2,1,3,6,1,2],[2,3,1,2,1,3,2,1],[1,1,2,2,4.5,2,3,3]]
    target=t.randint(-8,1,(8,3,n),generator=rand).float()/8
    for i in range(8):
        for j in range(3):target[i,j,(seed+3*i+5*j)%n]=envelope[j][i]
    # Construct forcing from desired reference. All fractions are exactly representable here.
    initial=t.zeros_like(target[0])
    prior=t.cat([initial[None,:,:],target[:-1]])
    forcing=target-.5*prior
    return (initial.to(dev),forcing.to(dev)),target

def expected(target,theta):
    earliest=[];fields=[]
    for j in range(3):
        pos=next((i for i in range(8)if target[i,j].max().item()>=theta),None)
        earliest.append(0 if pos is None else pos+1)
        fields.append(t.zeros_like(target[0,j])if pos is None else target[pos,j])
    return earliest,t.stack(fields)

def body(x,u,limit):
    # A fresh summary for this interval. Zero means "not seen in the interval".
    first=t.zeros((x.shape[0],1),device=x.device,dtype=x.dtype)
    field=t.zeros_like(x)
    for i in range(len(u)):
        x=.5*x+u[i]
        high=t.amax(x,1,keepdim=True)>=limit
        take=high & (first==0)
        first=t.where(take,first+float(i+1),first)
        field=t.where(take,x,field)
    return x,first,field
class Bucket:
    """Everything stays on a single stream. Input and threshold are refreshed on every invocation."""
    def __init__(self,args,length,graph):
        x,u=args
        self.x=t.empty_like(x);self.u=t.empty_like(u[:length])
        self.limit=t.tensor([4.],device=x.device)
        self.graph=None
        self.calls=0
        if graph:
            self.x.copy_(x);self.u.copy_(u[:length])
            for _ in range(3):self.out=self.build()
            self.stream=t.npu.current_stream()
            self.stream.synchronize()
            self.graph=t.npu.NPUGraph()
            with t.npu.graph(self.graph,stream=self.stream):self.out=self.build()
            self.stream.synchronize()
    def build(self):
        self.calls+=1
        return body(self.x,self.u,self.limit)
    def apply(self,x,u,theta,refresh=True):
        assert x.shape==self.x.shape and u.shape==self.u.shape
        self.x.copy_(x);self.u.copy_(u)
        if refresh:self.limit.fill_(theta)
        if self.graph is None:self.out=self.build()
        else:
            assert self.stream==t.npu.current_stream()
            self.graph.replay()
        return self.out

def solve(plan,args,theta,span):
    x,u=args
    out=t.zeros_like(x,device='cpu')
    n=x.shape[1]
    marks=[0]*3
    times=[];data=0
    for start in range(0,8,span):
        if plan is None:
            batch=[]
            for j in range(start,start+span):
                x=.5*x+u[j]
                batch.append(x)
            group=t.stack(batch)if span>1 else x[None,:,:]
            # copy=True also isolates the CPU path from the returned source.
            cpu=group.to('cpu',copy=True)
            data+=group.numel()*4
            for k,r in enumerate(cpu.amax(dim=2).tolist()):
                for i,value in enumerate(r):
                    if value>=theta and not marks[i]:
                        marks[i]=start+k+1
                        out[i].copy_(cpu[k,i])
        else:
            x,index,fields=plan.apply(x,u[start:start+span],theta)
            ids=index.to('cpu',copy=True).flatten().tolist()
            cpu=fields.to('cpu',copy=True)
            data+=(index.numel()+fields.numel())*4
            for i,value in enumerate(ids):
                if value and not marks[i]:
                    marks[i]=start+int(value)
                    out[i].copy_(cpu[i])
        times.append((start+span,clock(),marks.copy()))
    return marks,out,times,data

def mistakes(args,target,device):
    x,u=args
    expected4,ref4=expected(target,4.)
    errors={}
    for name,seq in [('end',[7]),('even',[1,3,5,7]),('strict',range(8)),('last',range(8))]:
        found=[0]*3
        for j in seq:
            for i,v in enumerate(target[j].amax(1).tolist()):
                if (v>4 if name=='strict'else v>=4)and (not found[i]or name=='last'):found[i]=j+1
        errors[name]=found
        assert found!=expected4
    p=Bucket(args,8,device)
    _,old,out=p.apply(x,u,4.)
    private=out.clone()
    _,stale,_=p.apply(x,u,5.,False)
    def ids(v):return list(map(int,v.flatten().cpu().tolist()))
    before=ids(stale)
    _,fresh,new=p.apply(x,u,5.)
    assert before==expected4 and ids(fresh)==expected(target,5.)[0]
    assert t.equal(private.cpu(),ref4)and t.equal(new.cpu(),expected(target,5.)[1])
    # Structural proof that maxima and first-hit indices alone cannot verify the field.
    wrong=ref4.clone();j=int(ref4[0].argmin())
    wrong[0,j]-=.125
    assert ref4[0].max()==wrong[0].max()and not t.equal(ref4,wrong)
    errors.update(before=before,after=ids(fresh),old_after=ids(old),alias=out.data_ptr()==new.data_ptr(),
        field=sha(private.cpu()),held=sha(out.cpu()),changed=sha(wrong),changed_column=j,mode='graph'if device else 'eager')
    return errors
