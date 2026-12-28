"""Four processes. Compare every owning slice, not just the final norm."""
from layout import *
import numpy as np

def inputs(shape,kind='impulse'):
    a=np.zeros(shape);a[1,4,3]=1
    if kind=='impulse':return a
    i,j,k=np.indices(shape)
    return ((i*7+j*3+k*13+i*j*5+k*k)%23-11).astype(float)/8+a

def oracle(x):
    z=np.fft.rfft(x,axis=-1)
    y=np.fft.fft(z,axis=1)
    full=np.fft.rfftn(x)
    assert np.allclose(np.fft.fft(y,axis=0),full)
    return z,y,full

def local(v,rank,stage):
    i,j=divmod(rank,2)
    x,y,k=v.shape
    box=[(part(x,i),part(y,j),slice(None)),(part(x,i),slice(None),part(k,j)),
         (slice(None),part(y,i),part(k,j))][stage]
    return v[box].copy()

def pack(x,p):
    assert x.shape==tuple(p['source'])
    out=np.zeros(sum(p['send']),dtype=x.dtype)
    for k,seg in enumerate(np.split(x,np.cumsum(p['cuts'])[:-1],axis=p['split'])):
        start=p['so'][k]
        assert seg.shape==p['blocks'][k]
        out[start:start+seg.size]=seg.ravel()
    return out

def unpack(x,p,swap=False):
    parts=[x[j:j+n].reshape(shape)for j,n,shape in zip(p['ro'],p['taken'],p['pieces'],strict=True)]
    return np.concatenate(parts[::-1]if swap else parts,axis=p['join'])

def move(x,c,p,bad=False):
    from mpi4py import MPI
    assert c.rank==p['member']
    send=pack(x,p)
    recv=np.empty(sum(p['recv']),dtype=x.dtype)
    t=MPI.C_DOUBLE_COMPLEX if np.iscomplexobj(x)else MPI.INT64_T
    c.Alltoallv([send,p['send'],p['so'],t],[recv,p['recv'],p['ro'],t])
    return unpack(recv,p,bad),send,recv

def trace_tags(shape,r,comms,plans):
    x,y,z=shape;k=z//2+1
    alltags=np.arange(x*y*k,dtype=np.int64).reshape(x,y,k)+1
    block=local(alltags,r,0)
    log=[]
    for j,stage in enumerate([1,2,1,0]):
        after,send,recv=move(block,comms[j],plans[j])
        np.testing.assert_array_equal(after,local(alltags,r,stage))
        log.append(dict(input=block.ravel().tolist(),pack=send.tolist(),recv=recv.tolist(),out=after.ravel().tolist()))
        block=after
    return log

def gap(x,y):
    return float(abs(x-y).max(initial=0))

def trial(shape,r,comms,plans,kind,issue):
    x=inputs(shape,kind)
    z,y,g=oracle(x)
    before=local(x,r,0)
    first=np.fft.rfft(before,axis=2)
    second,_,_=move(first,comms[0],plans[0])
    third=np.fft.fft(second,axis=1)
    flip=r==0 and issue in ('flip','both')
    fourth,_,_=move(third,comms[1],plans[1],flip)
    freq=np.fft.fft(fourth,axis=0)
    truth=local(g,r,2)
    err=[gap(f,t)for f,t in zip((first,second,third,fourth,freq),
        (local(z,r,0),local(z,r,1),local(y,r,1),local(y,r,2),truth))]
    v=np.fft.ifft(freq,axis=0)
    if r==0 and issue=='both':
        v=np.roll(v,shape[0]//2,axis=0)
    u,_,_=move(v,comms[2],plans[2])
    p,_,_=move(np.fft.ifft(u,axis=1),comms[3],plans[3])
    a=np.fft.irfft(p,n=shape[2],axis=2)
    def vector(w):return [[float(q.real),float(q.imag)]for q in w]
    out=dict(stages=err,norm=[float(np.sum(abs(s)**2))for s in (freq,truth)],
        magnitude=gap(abs(freq),abs(truth)),line=vector(fourth[:,0,0]),freq=vector(freq[:,0,0]),
        true=vector(truth[:,0,0]),error=gap(a,before),
        argmax=np.unravel_index(abs(a-before).argmax(),a.shape))
    out['argmax']=list(map(int,out['argmax']))
    if shape==(4,6,8)and kind=='impulse':
        out['delta']=(a-before).ravel().tolist()
    if issue=='normal':assert max(err+[out['error']])<1e-10
    if issue=='both':assert out['error']<1e-10
    return out

def process(world,shape,pad,groups):
    r=world.rank
    plans=ledger(shape,pad)[r]
    a,b=groups;comms=(a,b,b,a)
    tags=trace_tags(shape,r,comms,plans)
    logs={}
    for kind in ('impulse','mixed'):
        for issue in (('normal','flip','both')if shape[0]==4 and not pad else ('normal',)):
            logs[kind+'/'+issue]=trial(shape,r,comms,plans,kind,issue)
    for k,v in logs.items():
        if 'normal' not in k:assert v['magnitude']<1e-10
    return dict(rank=r,tags=tags,plan=plans,checks=logs)

def main():
    import sys,mpi4py
    from mpi4py import MPI
    world=MPI.COMM_WORLD
    assert world.size==4
    row,col=divmod(world.rank,2)
    groups=world.Split(row,col),world.Split(col,row)
    answer={}
    for n in [(4,6,8),(4,6,7),(4,6,9),(5,7,12)]:
        for pad in (False,True):
            key='x'.join(map(str,n))+('/pad'if pad else '/exact')
            v=process(world,n,pad,groups)
            answer[key]=dict(shape=n,padded=pad,ranks=world.gather(v))
    for c in groups:c.Free()
    if not world.rank:dump(sys.argv[1],dict(version=MPI.Get_library_version().splitlines()[0],
        binding=mpi4py.__version__,numpy=np.__version__,cases=answer))
if __name__=='__main__':main()
