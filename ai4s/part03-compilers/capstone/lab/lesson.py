"""Probe validation, graph specialization, AOT boundaries and counterexamples."""
from transform import *
from torch._dynamo.backends.common import aot_autograd
from torch._functorch.aot_autograd import make_boxed_func
from torch._functorch.partitioners import min_cut_rematerialization_partition,default_partition
from torch._functorch import config
def hand():
    a=t.tensor([[2.,1.],[-1.,3.]],requires_grad=True)
    b=t.tensor([[0.,2.],[3.,1.],[2.,-1.]],requires_grad=True)
    i=t.tensor([0,1,1,0,0]);j=t.tensor([1,1,1,2,0])
    g=t.tensor([1.,-1.,3.,2.,4.])
    table=a@b.T;k=i*3+j
    base=(a.index_select(0,i)*b.index_select(0,j)).sum(1)
    other=table.flatten().index_select(0,k)
    da,db=t.autograd.grad(base,(a,b),g)
    da2,db2=t.autograd.grad(other,(a,b),g)
    assert all(t.equal(p,q) for p,q in [(base,other),(da,da2),(db,db2)])
    du=t.zeros_like(table)
    for r,c,v in zip(i,j,g):du[r,c]+=v
    assert t.equal(da,du@b)and t.equal(db,du.T@a)
    changed=j.clone();changed[0]=0
    stale=table.flatten().index_select(0,k)
    expected=table[i,changed]
    bad_i=t.tensor([0]);bad_j=t.tensor([3])
    err={}
    for tag,s,q in [('past',bad_i,bad_j),('negative',t.tensor([1]),t.tensor([-1])),
           ('wrong_length',i,j[1:]),('dtype',i.int(),j),('row',t.tensor([2]),t.tensor([0]))]:
        try:validate(2,3,s,q)
        except ValueError as exc:err[tag]=str(exc)
        else:raise AssertionError
    try:b.index_select(0,bad_j)
    except IndexError as exc:err['separate']=str(exc)
    flat=table.flatten().index_select(0,bad_i*3+bad_j)
    return dict(table=table.tolist(),x=a.tolist(),y=b.tolist(),i=i.tolist(),j=j.tolist(),k=k.tolist(),g=g.tolist(),
        output=base.tolist(),da=da.tolist(),db=db.tolist(),dtable=du.tolist(),flat=flat.item(),
        changed=changed.tolist(),stale=stale.tolist(),correct=expected.tolist(),rejects=err)
def wrong_activation(x,y,a,b,c,i,j):
    left=t.relu(t.index_select(x,0,i)@a)
    right=t.tanh(t.index_select(y,0,j)@b)
    return (left*right).sum(1)+c
def extra(x,y,a,b,c,i,j):
    left=t.tanh(t.index_select(x,0,i)@a)
    right=t.tanh(t.index_select(y,0,j)@b)
    return (left*right).sum(1)+c,left
def normalize_batch(x,y,a,b,c,i,j):
    left=t.tanh(t.index_select(x,0,i)@a)
    right=t.tanh(t.index_select(y,0,j)@b)
    return ((left-left.mean(0))*right).sum(1)+c
def scalar(x,y,a,b,c,i,j):
    if int(j.max().item())>=y.shape[0]:raise IndexError
    return pairs(x,y,a,b,c,i,j)
def guard():
    out={}
    for key,fn,kw in [('legal',pairs,{}),('disabled',pairs,{}),('budget',pairs,dict(limit=4095)),
        ('unknown',pairs,dict(validated=False)),('other',wrong_activation,{}),('more',extra,{}),('batch',normalize_batch,{})]:
        t._dynamo.reset()
        r=[]
        opt=dict(validated=True);opt.update(kw)
        f=make(r,'pairs'if key=='disabled'else 'grid',detail=True,fn=fn,**opt)
        args,g=request(8,128,256)
        def run(op):
            x=ready(args,True)
            val=op(*x);vs=val if isinstance(val,tuple) else (val,)
            grad=t.autograd.grad(sum(v.square().sum()for v in vs),x[:5])
            return [*vs,*grad]
        a=run(fn);b=run(f)
        errors=compare(b,[x.double()for x in a])
        assert len(r)==1 and (not r[0]['unchanged'])==(key=='legal')
        out[key]=dict(received=r[0],errors=errors)
    t._dynamo.reset();events=[]
    with t._dynamo.config.patch(capture_scalar_outputs=False):
        try:make(events,'grid',fn=scalar,validated=True)(*args)
        except Exception as exc:
            out['scalar']=dict(kind=type(exc).__name__,message=str(exc).split('from user code:')[0][:500],backend_calls=len(events))
        else:raise AssertionError('unexpectedly captured scalar')
    assert out['scalar']['backend_calls']==0 and 'guard' in out['scalar']['message']
    return out
def schedule():
    out={}
    for dynamic in [False,True]:
        t._dynamo.reset()
        records=[]
        fn=make(records,'grid',validated=True,detail=True)
        rows=[]
        for m,mode in [(24,'mixed'),(256,'mixed'),(256,'reverse'),(1024,'mixed'),(1,'mixed'),(0,'mixed'),(24,'mixed')]:
            x,g=request(8,128,m,mode=mode)
            if dynamic and m>1:
                for i in x[-2:]:t._dynamo.mark_dynamic(i,0)
            start=len(records)
            v=fn(*x)
            err=compare([v],[reference(x,g)[0]])
            rows.append(dict(m=m,mode=mode,submitted=len(records)-start,result=brief(v),error=err))
        out['marked' if dynamic else 'fixed']=dict(graphs=records,requests=rows)
    return out
def capture(kind,mode):
    t._dynamo.reset()
    data,x,g,ref=shape_case(8,128,256)
    values=ready(x,True)
    records=[];markers=[]
    ids={a.untyped_storage()._cdata:i for i,a in enumerate(values)}
    z=dict(graphs=records,order=markers)
    def split(graph,args,**kw):
        markers.append('partition');z['joint']=signature(graph)
        z['forward_user']=kw['num_fwd_outputs']
        with config.patch(activation_memory_budget=0. if mode=='tight'else 1.):
            return (default_partition if mode=='default'else min_cut_rematerialization_partition)(graph,args,**kw)
    def wrap(role):
        def compiler(gm,args):
            z[role]=signature(gm)
            markers.append('compile_'+role)
            def run(*args):
                markers.append('run_'+role)
                out=gm(*args)
                if role=='forward':
                    slots=[]
                    for v in out:
                        s=v.untyped_storage()
                        idx=ids.setdefault(s._cdata,len(ids))
                        slots.append(dict(shape=list(v.shape),dtype=str(v.dtype),stride=list(v.stride()),owner=idx,storage=s.nbytes(),
                           bytes=v.numel()*v.element_size()))
                    z['slots']=slots
                    extra={r['owner']:r['storage']for r in slots[z['forward_user']:] if r['owner']>=len(values)}
                    z['extra_bytes']=sum(extra.values())
                return out
            return make_boxed_func(run)
        return compiler
    target=aot_autograd(fw_compiler=wrap('forward'),bw_compiler=wrap('backward'),partition_fn=split)
    f=make(records,kind,target,True,validated=True)
    z['errors']=compare(evaluate(f,values,g),ref)
    return z
def main(out):
    bind();r=dict(hand=hand(),guard=guard(),schedule=schedule(),split={})
    print('SCALAR',r['guard']['scalar'],flush=True)
    for k,v in r['schedule'].items():
        print(k,[e['submitted']for e in v['requests']],[a['decision']for a in v['graphs']],flush=True)
    for k in ('pairs','rows','grid'):
        for m in ('default','cut','tight'):
            v=r['split'][k+'_'+m]=capture(k,m)
            print('AOT',k,m,v['extra_bytes'],[r['owner']for r in v['slots']],flush=True)
    save(out,r)
if __name__=='__main__':main(sys.argv[1])
