"""Two numerical contracts. No framework-specific update or reduction in the reference."""
import hashlib,sys,os,json,math,re
from pathlib import Path
import numpy as np
R=(64,31,21,13,7,3,1,0)
B,F,E,T,L=8,37,140,16,64
def dump(file,contents):
    with Path(file).open('x')as f:json.dump(contents,f,allow_nan=False,indent=1)
def load(file):return json.loads(Path(file).read_text())
def sha(x):return hashlib.sha256(x if isinstance(x,bytes)else x.encode()).hexdigest()
def canon(x):
    s=re.sub(r'0x[0-9a-fA-F]{6,}','0xADDR',str(x))
    return re.sub(r'(?:[\w.-]+/)+([\w.-]+\.py)',r'\1',s).replace('/program.py','program.py')
def ascending():
    return np.repeat(np.arange(B,dtype=np.int64),R)
def fields():
    x=(np.arange(E*F).reshape(E,F)%11-5).astype(np.float32)/4
    base=(np.arange(B*F).reshape(B,F)%7-3).astype(np.float32)/4
    w=(np.arange(B*F).reshape(B,F)%9-4).astype(np.float32)/8
    return base,x,w
def example(index=None):
    base,x,w=fields()
    return base,x,ascending()if index is None else index,w
def indices(values,rows,kind=np.int64):
    if np.ndim(values)!=1 or not np.issubdtype(values.dtype,np.signedinteger):raise TypeError('rank or dtype')
    if rows<1 or len(values)==0:raise ValueError('require a nonempty input')
    if kind not in (np.int32,np.int64):raise TypeError('destination dtype')
    lo,hi=int(values.min()),int(values.max())
    if lo<0 or hi>=rows:raise ValueError('destination outside table')
    if hi>np.iinfo(kind).max:raise OverflowError('not representable')
    return values.astype(kind,copy=True)
def table_plan(i,kind):
    i=indices(i,B)
    if len(i)!=E:raise ValueError('wrong number of contributions')
    groups=np.full((B,16,4),E,dtype=kind)
    for k in range(B):
        at=np.flatnonzero(i==k)
        if len(at)>64:raise ValueError('row exceeds capacity')
        groups[k].reshape(-1)[:len(at)]=at
    return groups.reshape(-1)
def verify_plan(plan,i):
    if plan.shape!=(B*64,)or plan.dtype not in (np.int32,np.int64):raise ValueError('shape or type')
    for row,group in enumerate(plan.reshape(B,64)):
        active=np.flatnonzero(i==row)
        if not np.array_equal(active,group[:len(active)])or not (group[len(active):]==E).all():
            raise ValueError('plan no longer describes this table')
def sparse(base,x,i,w,zero=False):
    i=indices(i,len(base))
    if len(i)!=len(x)or x.shape[1]!=base.shape[1]or w.shape!=base.shape:raise ValueError('layout')
    y=base.astype(np.float64)
    if zero:y.fill(0)
    dx=np.empty_like(x,dtype=np.float64)
    for e,k in enumerate(i):
        for j in range(x.shape[1]):
            y[k,j]+=float(x[e,j])
            dx[e,j]=float(w[k,j])
    return dict(y=y,loss=np.array((y*w).sum()),db=None if zero else w.copy(),dx=dx)
def seed():
    return ((np.arange(B*L,dtype=np.int32).reshape(B,L)%17-8).astype(np.float32)/8,np.array(.25,dtype=np.float32))
def evolve(x,a,steps=T):
    """Send to two receivers, instead of reading a rolled array."""
    c=float(a);x=x.astype(np.float64)
    frames=[x]
    for _ in range(steps):
        y=np.zeros_like(x)
        for j in range(x.shape[1]):
            y[:,j]+=(1-c)*x[:,j]
            y[:,(j+1)%x.shape[1]]+=c*x[:,j]
        frames.append(y);x=y
    dx=2*x;each=[]
    for q in reversed(frames[:-1]):
        g=np.zeros_like(q);da=0.
        for j in range(q.shape[1]):
            nxt=dx[:,(j+1)%q.shape[1]]
            g[:,j]=(1-c)*dx[:,j]+c*nxt
            da+=np.sum(q[:,j]*(nxt-dx[:,j]))
        dx=g;each.append(float(da))
    return dict(final=x,history=np.stack(frames[1:]),loss=np.array(np.sum(x*x)),dx=dx,
                da=np.array(sum(each)),parts=np.array(each[::-1]))
def check(actual,expected,exact=False):
    a=np.asarray(actual);b=np.asarray(expected)
    if a.shape!=b.shape or a.dtype!=np.float32:raise AssertionError((a.shape,b.shape,a.dtype))
    if not np.all(np.isfinite(a)):raise AssertionError('non-finite')
    np.testing.assert_allclose(a,b,rtol=0 if exact else 3e-5,atol=0 if exact else 2e-6)
    return float(np.max(np.abs(a.astype(np.float64)-b)))
def inspect(got,ref,exact):
    out={}
    for k,v in got.items():
        if v is None:
            assert ref[k]is None
            out[k]=None;continue
        z=np.asarray(v)
        out[k]=dict(error=check(z,ref[k],exact),sha=sha(z.tobytes()),shape=list(z.shape),
                values=z.flatten()[:6].tolist(),size=z.nbytes)
    return out
def fixtures():
    b,x,i,w=example()
    q=sparse(b,x,i,w);zero=sparse(b,x,i,w,True);z=evolve(*seed())
    g=table_plan(i,np.int32);verify_plan(g,i)
    bad={}
    for name,u in [('negative',-1),('past',8),('wrap',2**32+1),('narrow',2**31+1)]:
        j=i.copy();j[-1]=u
        try:indices(j,2**32 if name=='narrow'else B,np.int32)
        except (OverflowError,ValueError) as e:bad[name]=str(e)
        else:raise AssertionError
    j=i.copy();j[64]=0
    for name,fn in [('stale',lambda:verify_plan(g,i[::-1])),('oversize',lambda:table_plan(j,np.int32))]:
        try:fn()
        except ValueError as e:bad[name]=str(e)
        else:raise AssertionError
    a,c=seed()
    h=2**-15
    approx=float((evolve(a,float(c)+h)['loss']-evolve(a,float(c)-h)['loss'])/(2*h))
    assert abs(approx-z['da'])<2e-6
    simple={k:v.tolist()for k,v in evolve(np.array([[4,0,0,0]],dtype=np.float32),.25,2).items()}
    base=np.array([[1.,-2],[7.,1],[0.,5],[2.,4]])
    msg=np.array([[2.,1],[-1.,4],[5.,-2]])
    tiny=sparse(base,msg,np.array([2,0,2]),np.array([[1.,-1],[2.,3],[4.,-2],[3.,1]]))
    convert=lambda d:{k:v.tolist() if v is not None else None for k,v in d.items()}
    return dict(counts=list(R),indices=i.tolist(),table=g.tolist(),bad=bad,tiny=convert(tiny),
        base=b.tolist(),message=x.tolist(),weights=w.tolist(),direct=convert(q),zero=convert(zero),
        ring=convert(z),short=simple,difference=approx)
if __name__=='__main__':dump(sys.argv[1],fixtures())
