"""Two actual MPI ranks. The oracle uses face fluxes, the two workers use a row stencil."""
from pathlib import Path
import json,sys
import numpy as np

def initial():
    return np.array([8,8,8,8,80,16,16,16,16,16],dtype=np.float64)

def edges(x):
    dx=np.diff(x,axis=0)/8
    y=x.copy()
    y[1:]-=dx
    y[:-1]+=dx
    return y

def oracle(x,k=2):
    out=[]
    for _ in range(k):
        x=edges(x)
        out.append(x.tolist())
    return out

def window(z):
    return (z[:-2]+6*z[1:-1]+z[2:])/8

def extend(x,h,r):
    return np.concatenate((h,x,x[-1:]) if r else (x[:1],x,h))

class Pending:
    """The application deliberately refuses use until both requests have completed."""
    def __init__(self,c,tx,tag):
        self.tx=tx.copy()
        self.rx=np.empty_like(tx)
        p=1-c.rank
        self.active=True
        self.requests=[c.Irecv(self.rx,p,tag),c.Isend(self.tx,p,tag)]
    def reuse(self):
        if self.active:raise RuntimeError("send buffer still reserved")
        self.tx.fill(-1)
    def get(self):
        if self.active:raise RuntimeError("receive buffer still reserved")
        return self.rx
    def finish(self):
        from mpi4py import MPI
        MPI.Request.Waitall(self.requests)
        self.active=False

def one(c,x,tag,kind):
    r=c.rank
    edge=0 if r else -1
    if kind=='independent':
        op=Pending(c,x[edge:edge+1] if r else x[-1:],tag)
        denied=[]
        for fun in (op.reuse,op.get):
            try:fun()
            except RuntimeError as reason:denied.append(str(reason))
        assert len(denied)==2
        core=np.r_[x,x[-1]] if r else np.r_[x[0],x]
        mine=window(core) # Computes every owned position except the interface.
        op.finish()
        op.reuse()
        h=op.get()
        y=np.r_[window(np.r_[h,x[:2]]),mine] if r else np.r_[mine,window(np.r_[x[-2:],h])]
        return y,dict(sent=x[edge],recv=h[0],blocked=denied,interior=mine.tolist())
    old=x[edge]
    offer=old
    if kind=='provisional':
        offer=window(extend(x,[old],r))[edge]
    if kind=='closed':
        return window(extend(x,[old],r)),dict(sent=None,recv=None)
    send=np.array([offer])
    recv=np.empty_like(send)
    c.Sendrecv(send,1-r,tag,recv,1-r,tag)
    return window(extend(x,recv,r)),dict(sent=offer,recv=recv[0])

def run(c,x,k,tag,mode):
    r=c.rank
    p=1-r
    n=len(x)
    result=[]
    def record(y,wire):
        result.append(dict(out=y.tolist(),wire=wire))
    if mode=='two':
        assert n>=2
        tx=x[:2].copy() if r else x[-2:].copy()
        rx=np.empty_like(tx)
        c.Sendrecv(tx,p,tag,rx,p,tag)
        first=window(extend(x,rx,r))
        mine=first[1:] if r else first[:-1]
        ghost=first[:1] if r else first[-1:]
        record(mine,dict(sent=tx.tolist(),recv=rx.tolist(),derived=ghost[0],step=0))
        record(window(extend(mine,ghost,r)),dict(sent=None,recv=None,used=ghost[0],version=1))
        return result
    edge=0 if r else -1
    for j in range(k):
        kind='independent' if mode=='independent' else 'sync'
        if mode=='provisional':kind=mode
        if (mode=='seal1' and j==0) or (mode=='seal2' and j==1):kind='closed'
        y,wire=one(c,x,tag+j,kind)
        wire.update(step=j)
        if j==0:
            self0=x[edge]
            neighbor0=wire['recv']
        if j==1 and mode in ('cache','oldflux'):
            # Still send and receive this turn. Select the wrong buffer only in the consumer.
            use_self=x[edge] if mode=='cache' else self0
            local=window(extend(x,[x[edge]],r))
            y[edge]=local[edge]+(neighbor0-use_self)/8
            wire.update(used=[use_self,neighbor0],versions=[1 if mode=='cache' else 0,0])
        elif wire['recv'] is not None:
            wire.update(used=[x[edge],wire['recv']],versions=[j,j] if kind!='provisional' else [j,'temporary'])
        record(y,wire)
        x=y
    return result

def report(c):
    from mpi4py import MPI
    import mpi4py
    r=c.rank
    a=initial()
    results={}
    ref=oracle(a,4)
    for k in (5,3,7,1,9):
        x=(a[k:] if r else a[:k]).copy()
        jobs=['sync','independent','two']
        if k==5:jobs+=['seal1','seal2','cache','oldflux','provisional']
        if min(k,len(a)-k)<2:jobs=['sync']
        for i,name in enumerate(jobs):
            steps=2 if name=='two' else 4
            rows=run(c,x,steps,100*k+10*i,name)
            ranks=c.allgather(rows)
            frames=[]
            for j,(left,right) in enumerate(zip(*ranks,strict=True)):
                vals=left['out']+right['out']
                diff=np.array(vals)-ref[j]
                frames.append(dict(y=vals,total=sum(vals),delta=diff.tolist(),gap=float(abs(diff).max()),
                                   wire=[left['wire'],right['wire']]))
            if name in ('two','independent','sync'):assert not any(f['gap'] for f in frames)
            results[f'{k}/{name}']=frames
    assert results['5/oldflux'][1]['total']==192 and results['5/oldflux'][1]['gap']==3.125
    assert results['5/seal2'][1]['total']==192 and results['5/seal2'][1]['gap']==4.875
    return dict(size=c.size,mpi=MPI.Get_library_version().splitlines()[0],binding=mpi4py.__version__,
                initial=a.tolist(),frames=ref,cases=results)

if __name__=='__main__':
    from mpi4py import MPI
    comm=MPI.COMM_WORLD
    assert comm.size==2
    answer=report(comm)
    if comm.rank==0:
        with Path(sys.argv[1]).open('x')as f:json.dump(answer,f,indent=1,allow_nan=False)
