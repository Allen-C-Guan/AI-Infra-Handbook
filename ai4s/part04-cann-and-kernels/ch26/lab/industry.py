"""A true CSR reduction supplied by ops-gnn, with explicit adjoints if needed."""
from fan import *

class Restore(t.autograd.Function):
    @staticmethod
    def forward(ctx,x,d,op):
        ctx.save_for_backward(d)
        return op(x)
    @staticmethod
    def backward(ctx,g):
        d,=ctx.saved_tensors
        return g.index_select(0,d),None,None

def main(root,dev,wait,seed):
    assert dev!='cpu'
    meta=open_fan(sys.argv[3])
    import ops_gnn as gnn
    path=Path(gnn.__file__).parent
    assert gnn._pybind.npu_arch=='dav-3510'
    records={};watch={}
    for i,(name,n) in enumerate([('skew',1),('skew',512),('skew',2048),('even',2048),('hot',2048)]):
        data,expected=fill(dev,name,n,2)
        x,d,h,l,p,w=data
        shared=t.tensor([boundaries(name)],dtype=t.long,device=dev)
        def flat(q,p=p):return gnn.segment_sum_csr(q,p)
        def batch(q,p=shared,c=n):return gnn.segment_sum_csr(q.reshape(c,140,37),p).flatten(0,1)
        out={}
        refs={'flat':flat,'batched':batch}
        for k,op in refs.items():
            val,clock=timed(lambda:op(x),wait)
            verify(val,expected)
            new=op(-x);wait()
            verify((val,new),(expected[0],-expected[0]))
            assert not t._C._is_alias_of(val,new)
            z=op(x.requires_grad_());ok=z.requires_grad
            if ok:verify(t.autograd.grad(z,x,h)[0],expected[1:])
            x.requires_grad_(False)
            out[k]=dict(natural_grad=ok,cold=clock,layout=stamp(val))
        candidates={'scatter':native(data)['scatter'],'matrix':native(data)['matrix'],
            'page':wrap(Plan(boundaries(name),5)),'fan':options(boundaries(name),d)['fan']}
        pool=jobs(candidates,data)
        pool['front'].update({k:lambda fn=fn,x=x:fn(x)for k,fn in refs.items()})
        for k,fn in refs.items():
            def restored(q,op=fn,d=d):return Restore.apply(q,d,op)
            f=fn if out[k]['natural_grad']else restored
            pool['train'][k]=jobs({'f':f},data)['train']['f']
        times=timed_jobs(pool,expected,wait,seed+i,23)
        records[f'{name}_{n}']=dict(grad=out,inputs=[digest(v)for v in data],ptr=stamp(shared),times=times)
        print('vendor',name,n,out['flat']['natural_grad'],times['front']['median'],times['train']['median'],flush=True)
        if n==512:watch={g+'_'+k:v[k] for g,v in pool.items() for k in refs}
    return dict(cases=records,library=meta,events=profile(watch,root/'trace',3,seed),
        vendor={n:sha((path/n).read_bytes())for n in ['950/_pybind.so','950/libopsgnn_npu_kernel-950.so','segment_csr.py']})
if __name__=='__main__':serial(main)
