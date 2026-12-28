"""Independent MPI buffers and one field swap with legal transport metadata."""
from mpi4py import MPI
import mpi4py,numpy as np,sys
from contract import *
def trial(c):
    i=c.rank
    assert c.size==4
    example=basic()
    x=np.array(example['x'][i],dtype='f')
    a=x.copy()
    c.Allreduce(x,a)
    chunk=np.empty(4,'f')
    c.Reduce_scatter_block(x,chunk)
    joined=np.empty_like(a)
    c.Allgather(chunk,joined)
    halo=np.empty_like(x)
    c.Sendrecv(x,(i+1)%4,recvbuf=halo,source=(i-1)%4)
    cases={}
    for k,m in routes.items():
        s=m[i];r=transpose(m)[i]
        z=np.empty(sum(r),dtype='f')
        c.Alltoallv([x[:sum(s)],s,MPI.FLOAT],[z,r,MPI.FLOAT])
        cases[k]=z.tolist()
        assert cases[k]==example['expected'][k][i]
    fields={'a':x,'b':10*x+7}
    order=['b','a']if i==1 else ['a','b']
    got=[]
    for k in order:
        u=np.empty_like(x)
        c.Allreduce(fields[k],u)
        got.append(u.tolist())
    assert np.array_equal(joined,a)
    review={}
    for k,z in variations():
        gathered=c.allgather(z[i])
        review[k]=verify(gathered)
    return dict(rank=i,merged=a.tolist(),chunk=chunk.tolist(),full=joined.tolist(),halo=halo.tolist(),
                tables=cases,order=order,observed=got,precheck=review)
if __name__=='__main__':
    c=MPI.COMM_WORLD
    rows=c.gather(trial(c))
    if not c.rank:save(sys.argv[1],dict(ranks=rows,mpi=MPI.Get_library_version().splitlines()[0],binding=mpi4py.__version__))
