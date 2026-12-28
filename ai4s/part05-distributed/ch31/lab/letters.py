"""A common four-way interface. Never issue an incompatible count or operation to test a failure."""
from contract import *
from world import *
def ring(x,i):
    send=x.contiguous()
    recv=t.empty_like(send)
    ops=[dist.P2POp(dist.isend,send,(i+1)%4),dist.P2POp(dist.irecv,recv,(i-1)%4)]
    jobs=dist.batch_isend_irecv(ops)
    for request in jobs:request.wait()
    return recv,len(jobs)

def allrows(x,n):
    out=x.new_empty((n*x.shape[0],*x.shape[1:]))
    dist.all_gather_into_tensor(out,x.contiguous())
    return out
def parts(x):
    out=x.new_empty((x.shape[0]//4,*x.shape[1:]))
    dist.reduce_scatter_tensor(out,x.contiguous())
    return out

class Deliver:
    def __init__(self,plan,i,method):
        self.src=plan[i]
        self.recv=transpose(plan)[i]
        self.slot=max(map(max,plan))
        self.method=method
        self.i=i
        self.occupied=(0 in (sum(self.src),sum(self.recv)))
        # An application choice: keep both buffers non-empty using one private element.
        self.tx=[n+int(j==i and self.occupied) for j,n in enumerate(self.src)]
        self.rx=[n+int(j==i and self.occupied) for j,n in enumerate(self.recv)]
    def __call__(self,x):
        m=x.shape[1:]
        assert x.shape[0]==sum(self.src)
        if self.method=='raw':
            y=x.new_empty((sum(self.recv),*m))
            dist.all_to_all_single(y,x.contiguous(),self.recv,self.src)
            return y
        if self.method=='variable':
            send=x.contiguous()
            if self.occupied:
                off=sum(self.src[:self.i])
                send=t.cat((send[:off],x.new_zeros((1,*m)),send[off:]))
            y=x.new_empty((sum(self.rx),*m))
            dist.all_to_all_single(y,send,self.rx,self.tx)
            if self.occupied:
                off=sum(self.recv[:self.i])
                return t.cat((y[:off],y[off+1:]))
            return y
        if self.method=='padded':
            send=x.new_zeros((4,self.slot,*m))
            off=0
            for j,count in enumerate(self.src):
                if count:send[j,:count].copy_(x[off:off+count])
                off+=count
            out=t.empty_like(send)
            dist.all_to_all_single(out,send)
            return t.cat([out[j,:count]for j,count in enumerate(self.recv)])
        if self.method=='fixed':
            assert len(set(self.src+self.recv))==1
            out=t.empty_like(x,memory_format=t.contiguous_format)
            dist.all_to_all_single(out,x.contiguous())
            return out
        raise ValueError(self.method)

def run(i,n,dev,p,seed,sync):
    example=basic()
    x=t.tensor(example['x'][i],device=dev,dtype=t.float32)
    a=x.clone()
    work=dist.all_reduce(a,async_op=True)
    work.wait()
    chunk=parts(x)
    joined=allrows(chunk,n)
    halo,count=ring(x,i)
    checks={}
    for name,matrix in routes.items():
        m=table(matrix)
        v=x[:sum(m['send'][i])]
        methods=['variable','padded']
        if dev=='cpu':methods.append('raw')
        if name=='block':methods.append('fixed')
        z={}
        for method in methods:
            call=Deliver(matrix,i,method)
            z[method]=call(v).tolist()
            assert z[method]==example['expected'][name][i]
        checks[name]=z
    intended=x*10+7
    dist.all_reduce(intended)
    fields={'a':x,'b':x*10+7}
    order=['b','a']if i==1 else ['a','b']
    outputs=[]
    for k in order:
        v=fields[k].clone()
        dist.all_reduce(v)
        outputs.append(v)
    sync()
    assert t.equal(outputs[0]+outputs[1],a+intended)
    assert a.tolist()==example['full'] and t.equal(joined,a)
    assert halo.tolist()==example['expected']['halo'][i]
    return dict(merged=a.tolist(),chunk=chunk.tolist(),full=joined.tolist(),halo=halo.tolist(),requests=count,
                tables=checks,order=order,ref=[a.tolist(),intended.tolist()],observed=[v.tolist()for v in outputs])
if __name__=='__main__':trial(run)
