"""MPI waits on the host. The timers in each event vector use the same local clock."""
from mpi4py import MPI
from strip import window,extend,edges
import numpy as np
from pathlib import Path
import sys,random,json,os

def once(c,x,job,observe):
    r=c.rank
    peer=1-r
    marks=[]
    clock=MPI.Wtime
    t0=clock()
    def mark(label):
        if observe:marks.append((label,(clock()-t0)*1e6))
    send=x[:1].copy() if r else x[-1:].copy()
    recv=np.empty_like(send)
    mark('packed')
    if job=='whole':
        c.Sendrecv(send,peer,42,recv,peer,42)
        mark('arrived')
        y=window(extend(x,recv,r))
    else:
        work=[c.Irecv(recv,peer,42),c.Isend(send,peer,42)]
        mark('posted')
        if job=='early':
            MPI.Request.Waitall(work)
            mark('arrived')
        mid=len(x)//2
        y=np.empty_like(x)
        y[1:mid]=window(x[:mid+1])
        mark('part1')
        if job=='poll':
            ok=MPI.Request.Testall(work)
            mark('complete'if ok else 'pending')
        y[mid:-1]=window(x[mid-1:])
        if r:y[-1]=(7*x[-1]+x[-2])/8
        else:y[0]=(7*x[0]+x[1])/8
        mark('inside')
        if job!='early':
            MPI.Request.Waitall(work) # Also valid with null requests after a successful Testall.
            mark('arrived')
        if r:y[0]=(recv[0]+6*x[0]+x[1])/8
        else:y[-1]=(x[-2]+6*x[-1]+recv[0])/8
    us=(clock()-t0)*1e6
    return y,us,marks

def measure(c,h,w,seed):
    rng=random.Random(seed)
    x=np.random.default_rng(seed).integers(-13,14,(2*h,w)).astype('f')
    answer=np.split(edges(x),2)[c.rank]
    a=np.split(x,2)[c.rank].copy()
    names=['whole','early','late','poll']
    order=[];samples={k:[]for k in names}
    first={};obs={k:[]for k in names}
    for z in range(-4,22):
        rng.shuffle(names)
        order.append(names.copy())
        for k in names:
            c.Barrier()
            y,time,marks=once(c,a,k,z>=15)
            assert np.array_equal(y,answer)
            if z==-4:first[k]=time
            if 0<=z<15:samples[k].append(time)
            if z>=15:obs[k].append(dict(marks=marks,end=time))
    return dict(height=h,cols=w,orders=order,samples=samples,first=first,diagnostic=obs)

if __name__=='__main__':
    c=MPI.COMM_WORLD
    assert c.size==2
    cpu=sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{cpu[c.rank%len(cpu)]})
    seed=int(sys.argv[2])
    trials={str(h):measure(c,h,65536,seed+h) for h in (4,16,64)}
    both=c.gather(dict(cpu=sorted(os.sched_getaffinity(0)),rank=c.rank,cases=trials))
    if not c.rank:
        with Path(sys.argv[1]).open('x')as f:json.dump(dict(seed=seed,ranks=both),f,indent=1)
