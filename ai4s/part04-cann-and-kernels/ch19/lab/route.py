"""Direct registration, selected dispatch, and the observed host/device path."""
from shared import *
def registry():
    rec={}
    for name in ('index_add','index_add_','index_add.out','scatter_add','scatter_add_','scatter_add.out',
        'index_select','index_select.out','gather','gather.out','index_select_backward','gather_backward'):
        op='aten::'+name
        table=t._C._dispatch_dump_table(op).splitlines()
        rec[op]={k:dict(direct=t._C._dispatch_has_kernel_for_dispatch_key(op,k),
             computed=t._C._dispatch_has_computed_kernel_for_dispatch_key(op,k),
             rows=[v for v in table if v.startswith(k+':')])for k in ('CPU','PrivateUse1','AutogradPrivateUse1')}
    return rec
def writes(q,dev,wait):
    dest=q.d[:,None].expand(-1,q.x.size(1)).contiguous()
    source=q.x.index_select(0,q.s)*q.w
    base=t.full_like(q.x,3.)
    buf=t.full_like(base,-999.)
    def reset():buf.fill_(-999.)
    jobs={'index':lambda:base.index_add(0,q.d,source),
          'index_in':lambda:buf.copy_(base).index_add_(0,q.d,source),
          'index_out':lambda:t.index_add(base,0,q.d,source,out=buf),
          'scatter':lambda:base.scatter_add(0,dest,source),
          'scatter_in':lambda:buf.copy_(base).scatter_add_(0,dest,source),
          'scatter_out':lambda:t.scatter_add(base,0,dest,source,out=buf)}
    truth=gold(to(q,'cpu'),False)[0]+3
    checks={}
    for k,call in jobs.items():
        reset();wait()
        y=call();wait()
        check(y,truth);assert bool((base==3.).all())
        reuse=y.data_ptr()==buf.data_ptr()
        assert reuse==('_' in k)
        checks[k]=dict(result=info(y),reused=reuse)
    return jobs,checks

def types(dev):
    base=t.arange(12,dtype=t.float32).reshape(4,3)
    rows=t.tensor([3,0,3]);x=base.to(dev)
    src=t.arange(9,dtype=t.float32).reshape(3,3).to(dev)
    ref=base.clone()
    for j,i in enumerate(rows):ref[i]+=src[j].cpu()
    outcome={}
    for dtype in (t.int32,t.int64):
        a=rows.to(device=dev,dtype=dtype)
        full=a[:,None].expand(3,3)
        for k,fn in {'index_select':lambda:x.index_select(0,a),'gather':lambda:x.gather(0,full),
               'index_add':lambda:x.index_add(0,a,src),'scatter_add':lambda:x.scatter_add(0,full,src)}.items():
            try:z=fn();check(z,base[rows]if k in ('gather','index_select')else ref);u='ok'
            except RuntimeError as e:u=str(e).splitlines()[0][:180]
            outcome[k+'_'+str(dtype).split('.')[-1]]=u
    return outcome

def route(q,mode):
    i=q.s[:,None].expand(-1,q.x.size(1))
    j=q.d[:,None].expand_as(i)
    if mode=='ready':i=i.contiguous();j=j.contiguous()
    def both():
        if mode=='row':
            m=q.x.index_select(0,q.s)*q.w
            y=t.zeros_like(q.x).index_add_(0,q.d,m)
        else:
            a,b=(i.contiguous(),j.contiguous())if mode=='convert'else(i,j)
            m=q.x.gather(0,a)*q.w
            y=t.zeros_like(q.x).scatter_add_(0,b,m)
        return y,*t.autograd.grad(y,(q.x,q.w),q.dy)
    return both,dict(shape=list(i.shape),stride=list(i.stride()),storage=i.untyped_storage().nbytes(),logical=i.numel()*i.element_size())
def main(dst,seed,npu):
    dev,wait,meta=setup(npu)
    root=Path(dst).resolve();root.mkdir()
    result=dict(about=meta,registry=registry(),dtype=types(dev))
    host=generate(4096,37)
    q=to(host,dev)
    r=inputs(q);ref=gold(host,False)
    ops={};fmt={}
    for key in ('row','view','ready','convert'):
        ops[key],fmt[key]=route(r,key);check(ops[key](),ref)
    # The small overload test is deliberately separate from the representation test.
    bench,checks=writes(to(generate(1024,37),dev),dev,wait)
    result.update(checks=checks,layout=fmt,expect=[info(v)for v in ref],
           rep=timing(ops,wait,seed,31),writes=timing(bench,wait,seed+1,31))
    for k,fn in ops.items():check(fn(),ref)
    for k,fn in bench.items():assert info(fn())==checks[k]['result']
    if npu:
        result['profile']=profile({**ops,**bench},root/'raw',n=5,seed=seed)
        for u in result['profile']['windows'][:10]:print(u['case'],[r['Type']for r in u['tasks']],flush=True)
    print('writes',result['writes']['median'],'paths',result['rep']['median'],flush=True)
    save(root/'route.json',result)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),'--npu'in sys.argv)
