"""Independent list arithmetic for chapters 10 and 26. No framework imports."""
import json,sys,hashlib
from pathlib import Path

def validate(ptr,edges):
    if not ptr or not all(type(a)is int for a in ptr):raise ValueError('integer vector')
    if ptr[0]!=0 or ptr[-1]!=edges:raise ValueError('endpoints')
    # Compare before any narrowing, subtraction or destination construction.
    if any(not 0<=v<=edges for v in ptr):raise ValueError('range')
    if any(a>b for a,b in zip(ptr,ptr[1:])):raise ValueError('monotonic')
def ref(x,ptr,c):
    validate(ptr,len(x))
    if c<1 or any(len(e)!=c for e in x):raise ValueError('width')
    y=[[0]*c for _ in ptr[1:]]
    for r,(lo,hi)in enumerate(zip(ptr,ptr[1:])):
        for e in range(lo,hi):
            for k in range(c):y[r][k]+=x[e][k]
    return y
def pull(g,ptr,c):
    validate(ptr,ptr[-1])
    if len(g)!=len(ptr)-1 or any(len(r)!=c for r in g):raise ValueError('upstream')
    return [g[r].copy() for r in range(len(g)) for _ in range(ptr[r],ptr[r+1])]
def case(name,x,ptr,g,v,c):
    y=ref(x,ptr,c)
    return dict(name=name,c=c,x=x,ptr=ptr,upstream=g,direction=v,y=y,dx=pull(g,ptr,c),
                half_squared=sum(n*n for r in y for n in r)/2,
                loss_gradient=pull(y,ptr,c),hvp=pull(ref(v,ptr,c),ptr,c))
def small():
    return case('small',[[2,-1],[3,4],[-1,2]],[0,1,1,3,3],
                [[5,-2],[7,3],[-3,4],[9,-1]],[[1,2],[-2,1],[5,-1]],2)
def wide():
    lengths=[0,1,2,5,32,97,1,2]
    ptr=[0]
    for k in lengths:ptr.append(ptr[-1]+k)
    c=37
    def mat(n,a,b,m):
        return [[(a*e+b*k)%m-m//2 for k in range(c)]for e in range(n)]
    q=case('device37',mat(ptr[-1],3,5,17),ptr,mat(len(lengths),5,2,13),
           mat(ptr[-1],1,3,7),c)
    q.update(lengths=lengths,dtype='float32',order='row-major',
             receiver=[j for j in range(8)for _ in range(lengths[j])])
    return q
def suite():
    return [small(),case('only',[[7]],[0,1],[[4]],[[1]],1),
            case('empty',[],[0,0,0],[[3,1],[-1,2]],[],2),case('no_rows',[],[0],[],[],2),
            wide()]
if __name__=='__main__':
    with Path(sys.argv[1]).open('x')as f:json.dump(suite(),f,separators=(',',':'))
