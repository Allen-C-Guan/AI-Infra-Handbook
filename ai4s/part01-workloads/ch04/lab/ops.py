"""A common request contract for the two CPU candidates. Never cache a graph by shape alone."""
from pathlib import Path
import torch,json,sys
from collections import Counter

def inputs(dtype=torch.float64):
    return (torch.tensor([[10,20],[4,8],[1,2],[7,6]],dtype=dtype),
            torch.tensor([2,0,2,2,0],dtype=torch.int64),
            torch.tensor([[2,-1],[3,4],[-2,5],[1,2],[4,-2]],dtype=dtype))

def reference(base,dst,src,alpha=1):
    # Serial double-precision arithmetic. Same explicit operand order for every edge.
    out=base.detach().double().clone()
    for i,j in enumerate(dst.tolist()):
        out[j]+=src[i].detach().double()*alpha
    return out

def table(dst,n):
    order=dst.argsort(stable=True)
    return order,torch.bincount(dst,minlength=n)

def segmented(base,src,layout,alpha=1):
    order,lengths=layout
    if order.numel()==0:
        return base+src.sum()*0
    packed=src.index_select(0,order)
    return base+alpha*torch.segment_reduce(packed,'sum',lengths=lengths)

def add(base,dst,src):
    return torch.index_add(base,0,dst,src)

def local(base,dst,src):
    out=base.clone()
    out.index_add_(0,dst,src)
    return out

def owned(base,dst,src):
    base.index_add_(0,dst,src)
    return base

def validate(base,dst,src):
    if base.ndim!=2 or src.ndim!=2 or dst.ndim!=1:raise ValueError('rank')
    if base.dtype!=src.dtype or base.dtype not in (torch.float64,torch.float32):raise ValueError('dtype')
    if dst.dtype not in (torch.int64,torch.int32):raise ValueError('index dtype')
    if len(src)!=len(dst) or base.size(1)!=src.size(1):raise ValueError('shape')
    if dst.numel() and (dst.min().item()<0 or dst.max().item()>=len(base)):raise ValueError('bounds')

def decide(base,dst,src,*,higher=False,cached=None):
    validate(base,dst,src)
    if higher:return 'index'
    if cached is not None and cached[0]==len(base) and torch.equal(cached[1],dst):
        return 'segment'
    return 'index'

def variants(a,i,s):
    with torch.no_grad():
        before=a.clone();target=torch.empty_like(a)
        y=add(a,i,s);z=torch.index_add(a,0,i,s,out=target)
        alias=a.view_as(a)
        old=a.clone()
        u=owned(a,i,s)
        assert alias.data_ptr()==u.data_ptr()==a.data_ptr() and target.data_ptr()==z.data_ptr()
        assert not torch.equal(alias,old)
        assert y.data_ptr()!=a.data_ptr() and torch.equal(z,y) and torch.equal(u,y)
        a.copy_(before)
    p=a.clone().requires_grad_()
    try:torch.index_add(p,0,i,s,out=target)
    except RuntimeError as e:reason=str(e)
    else:raise AssertionError('check out= derivative policy on this build')
    try:owned(p,i,s)
    except RuntimeError as e:leaf=str(e)
    else:raise AssertionError('check leaf policy on this build')
    return dict(out_error=reason,leaf_error=leaf,out_target_used=True,inplace_updates_alias=True)

def train(mode,alpha):
    a,i,x=inputs()
    a.requires_grad_();x.requires_grad_()
    y=a.index_add(0,i,x,alpha=alpha) if mode=='index' else segmented(a,x,table(i,len(a)),alpha)
    loss=y.square().sum()/2
    da,dx=torch.autograd.grad(loss,(a,x),create_graph=True)
    # For this loss, the HVP along all ones equals alpha^2 times the destination multiplicity per edge.
    assert torch.equal(da,y) and torch.equal(dx,y[i]*alpha)
    hv=(alpha**2)*torch.bincount(i,minlength=len(a))[i,None].expand_as(x).double()
    r=dict(y=y.tolist(),loss=loss.item(),dbase=da.tolist(),ds=dx.tolist(),expected_hvp=hv.tolist())
    try:
        hx,=torch.autograd.grad(dx.sum(),x)
    except RuntimeError as e:
        if mode!='segment' or '_segment_reduce_backward' not in str(e):raise
        r['failure']=str(e)
    else:
        assert torch.equal(hx,hv)
        r['hvp']=hx.tolist()
    eps=1/1024
    def first(z):
        out=reference(a,i,z,alpha)
        return alpha*torch.stack([out[t]for t in i.tolist()])
    fd=(first(x.detach()+eps)-first(x.detach()-eps))/(2*eps)
    assert torch.equal(fd,hv)
    return r

def profile(i32,alpha):
    from torch.profiler import profile as watch,ProfilerActivity,record_function
    a,idx,s=inputs(torch.float32)
    i=idx.int() if i32 else idx
    expected=reference(a,i,s,alpha)
    with watch(activities=[ProfilerActivity.CPU],record_shapes=True) as p:
        with record_function('audit'):
            a.index_add_(0,i,s,alpha=alpha)
    assert torch.equal(a.double(),expected)
    rows=[]
    for e in p.events():
        if e.name in ('aten::index_add_','aten::scatter_add_','aten::as_strided','aten::select'):
            rows.append(dict(name=e.name,parent=e.cpu_parent.name if e.cpu_parent else None,inputs=e.input_shapes))
    return dict(dtype=str(i.dtype),alpha=alpha,events=rows,y=a.tolist())

def main(path):
    torch.set_num_threads(1)
    a,i,s=inputs()
    order,lens=table(i,len(a))
    assert order.tolist()==[1,4,0,2,3] and lens.tolist()==[2,0,3,0]
    before=reference(a,i,s)
    z=segmented(a,s,(order,lens))
    assert torch.equal(before,z)
    cache=(len(a),i.clone(),(order,lens))
    changed=torch.tensor([0,2,2,2,0])
    assert torch.equal(lens,torch.bincount(changed,minlength=len(a)))
    wrong=segmented(a,s,cache[2]);gold=reference(a,changed,s)
    assert not torch.equal(wrong,gold)
    assert torch.equal(segmented(a,s,table(changed,len(a))),gold)
    assert decide(a,changed,s,cached=cache)=='index'
    assert decide(a,i,s,cached=cache)=='segment'
    assert decide(a,i,s,cached=cache,higher=True)=='index'
    bad=[]
    for v in (i.float(),i-1,i+2,i[:2]):
        try:decide(a,v,s,cached=cache)
        except ValueError as e:bad.append(str(e))
        else:raise AssertionError
    padded=torch.empty(5,4,dtype=s.dtype);padded[:,::2]=s
    view=padded[:,::2]
    extra={}
    for name,idx,source in [('noncontiguous',i,view),('broadcast',i,s[:1].expand_as(s)),('empty',i[:0],s[:0])]:
        expected=reference(a,idx,source)
        assert torch.equal(add(a,idx,source),expected)
        assert torch.equal(segmented(a,source,table(idx,len(a))),expected)
        extra[name]=dict(stride=source.stride(),y=expected.tolist())
    train_results={mode+str(k):train(mode,k) for mode in ('index','segment')for k in [1,2]}
    result=dict(torch=torch.__version__,revision=torch.version.git_version,
                base=a.tolist(),dst=i.tolist(),messages=s.tolist(),order=order.tolist(),counts=lens.tolist(),
                y=before.tolist(),other=changed.tolist(),required=gold.tolist(),stale=wrong.tolist(),
                variants=variants(a,i,s),bad=bad,other_views=extra,train=train_results,
                trace=[profile(k,scale)for k in (False,True)for scale in (1,2)])
    print(result['variants'],[(key,v.get('failure','passed'))for key,v in train_results.items()])
    print([(p['dtype'],p['alpha'],Counter(e['name']for e in p['events']))for p in result['trace']])
    with path.open('x')as f:json.dump(result,f,indent=2)
if __name__=='__main__':main(Path(sys.argv[1]))
