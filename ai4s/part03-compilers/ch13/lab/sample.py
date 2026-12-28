"""Host-side contracts, adversarial fixtures and independent answers."""
from pathlib import Path
import torch as t
import sys,json,hashlib
ROWS=4
M=[[2.,-1.],[3.,4.],[-1.,2.]]
Q=[[2.,0.],[0.,4.],[-2.,2.],[8.,-4.]]
UP=[[1.,-1.],[3.,2.],[-2.,4.],[7.,1.]]
CASES={
 'tail':([0,2,2],[0,1,1,3,3]),
 'last':([0,2,3],[0,1,1,2,3]),
 'one':([0,0,0],[0,3,3,3,3]),
 'empty':([],[0,0,0,0,0]),
 'zero':([0,2,2],[0,1,1,3,3]),
 'past':([0,2,4],[0,1,1,3,3]),
 'negative':([-1,2,2],[0,1,1,3,3]),
 'back':([0,2,2],[0,2,1,3,3]),
 'wrong':([0,2,3],[0,1,1,3,3]),
 'end':([0,2,2],[0,1,1,3,4])}
VALID=('tail','last','one','empty','zero')
BAD=('past','negative','back','wrong','end')
def write(f,x):
    with Path(f).open('x') as stream:json.dump(x,stream,indent=1,allow_nan=False)
def read(f):return json.loads(Path(f).read_text())
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def batch(key='tail',gaps=True):
    ids,ptr=CASES[key]
    x=t.tensor(M,dtype=t.float32)[:len(ids)]
    if key=='zero':x[2]=-x[1]
    i=t.tensor(ids,dtype=t.long);p=t.tensor(ptr,dtype=t.long)
    if gaps:
        base=x.new_full((len(x),5),777.)
        base[:,1::2]=x
        x=base[:,1::2]
        buf=i.new_full((2*len(i)+1,),-999)
        buf[1::2]=i
        i=buf[1::2]
    return x,i,p
def validate_shape(x,i,p,n=ROWS):
    if any(a.device.type!='cpu' or a.layout!=t.strided for a in (x,i,p)):raise ValueError('CPU strided')
    if x.dtype!=t.float32 or i.dtype!=t.long or p.dtype!=t.long:raise ValueError('dtype')
    if x.ndim!=2 or x.size(1)<1 or i.ndim!=1 or p.ndim!=1:raise ValueError('rank')
    if n<1 or p.size(0)!=n+1 or len(x)!=len(i):raise ValueError('domain')
def inspect(i,p,n=ROWS):
    if len(p)!=n+1 or n<1:raise ValueError('domain')
    if p[0]!=0 or p[-1]!=len(i):raise ValueError('endpoints')
    if any(a>b for a,b in zip(p,p[1:])):raise ValueError('order')
    if any(not (0<=k<n)for k in i):raise ValueError('destination')
    if any(k!=r for r in range(n)for k in i[p[r]:p[r+1]]):raise ValueError('membership')
def oracle(x,i,p,n=ROWS):
    validate_shape(x,i,p,n)
    ids,ptr=i.tolist(),p.tolist()
    inspect(ids,ptr,n)
    out=[[0.]*x.shape[1]for _ in range(n)]
    for row,j in zip(x.tolist(),ids):
        for c,v in enumerate(row):out[j][c]+=v
    return out
def metadata(u):
    if not isinstance(u,t.Tensor):return dict(type=type(u).__name__,value=str(u))
    return dict(type=type(u).__name__,shape=[str(v)for v in u.shape],stride=[str(v)for v in u.stride()],
        offset=str(u.storage_offset()),device=str(u.device),dtype=str(u.dtype),requires_grad=u.requires_grad)
def fixtures():
    data={}
    for key in CASES:
        args=batch(key)
        entry=dict(layout=list(map(metadata,args)),input=[v.tolist()for v in args])
        try:
            y=oracle(*args)
            entry.update(y=y,grad=[UP[j] for j in args[1].tolist()])
        except ValueError as e:entry['error']=str(e)
        data[key]=entry
    return data
if __name__=='__main__':
    write(sys.argv[1],fixtures())
