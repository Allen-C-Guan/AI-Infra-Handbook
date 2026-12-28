"""An alternative to unique_consecutive + searchsorted. Exercise only prevalidated endpoints."""
from packing import *
def compact(keys):
    if not keys.numel():return keys,keys
    head=t.cat((keys.new_ones(1,dtype=t.bool),keys[1:]!=keys[:-1]))
    groups=head.to(t.int64).cumsum(0)-1
    unique=keys[head]
    return unique,groups
def histogram(row,n):
    count=row.new_zeros(n)
    count.scatter_add_(0,row,t.ones_like(row))
    return t.cat((row.new_zeros(1),count.cumsum(0)))
def alternative(s,d,n,use_compact=True,use_hist=True):
    code=n*d+s
    p=code.argsort(stable=True)
    keys=code.index_select(0,p)
    unique,group=compact(keys) if use_compact else t.unique_consecutive(keys,return_inverse=True)
    r=unique//n
    return Table(histogram(r,n) if use_hist else rowptr(r,n),unique%n,r,invert(p,group))
def main(path,seed,npu):
    root=Path(path).resolve();root.mkdir()
    dev,wait,m=setup(npu)
    out=dict(about=m,seed=seed,cases={})
    for j,n in enumerate([128,1024,16384,65536]):
        host=mesh(n,2);q=host.on(dev)
        expected=plan(host.s,host.d,n)
        audit(expected,host)
        key=q.d*n+q.s
        p=key.argsort(stable=True);k=key.index_select(0,p)
        table=expected.on(dev)
        s,d=q.s,q.d
        jobs={'key':lambda:d*n+s,'sort':lambda:key.argsort(stable=True),
              'old_groups':lambda:t.unique_consecutive(k,return_inverse=True),
              'new_groups':lambda:compact(k),'old_ptr':lambda:rowptr(table.row,n),
              'new_ptr':lambda:histogram(table.row,n),
              'regular':lambda:plan(s,d,n),
              'heads':lambda:alternative(s,d,n,True,False),
              'bins':lambda:alternative(s,d,n,False,True),
              'both':lambda:alternative(s,d,n)}
        for label in ('regular','heads','bins','both'):check(jobs[label](),expected)
        check(compact(k),jobs['old_groups']())
        a=alternative(s,d,n)
        w=q.w.clone().requires_grad_()
        # Distinct group sensitivities force a readback for every original weight.
        sens=t.arange(len(a.col),device=dev,dtype=t.float32)
        gw,=t.autograd.grad(values(w,a),w,sens)
        check(gw.cpu(),sens.cpu()[expected.edge])
        rec=out['cases'][str(n)]=dict(plan=[info(z)for z in expected],gx=info(gw),max_key=int(key.max().cpu()),
                                      fits32=bool(n*n-1<=2**31-1))
        rec['times']=timing(jobs,wait,seed+j,31)
        print('BUILD',n,rec['times']['median'],flush=True)
        if npu and n==65536:out['trace']=profile(jobs,root/'raw',5,seed)
    save(root/'builder.json',out)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),'--npu'in sys.argv)
