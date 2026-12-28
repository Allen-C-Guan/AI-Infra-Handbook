"""A restricted 950DT training comparison using a shared position bias.
Never consume the reserved dpseOut field for training.
"""
from rows import *

def prep(keep,n_query,guard=True):
    # Public mask has True for excluded positions and needs an explicit query axis.
    empty=~keep.any(-1,keepdim=True)
    mask=~keep
    if guard:
        # If no key is valid, allow exactly one dummy key. The output is subsequently zeroed.
        mask=t.cat((mask[...,:1]&~empty,mask[...,1:]),-1)
    return mask.expand(-1,-1,n_query,-1).contiguous(),empty
def raw(q,k,v,b,mask,kind=0):
    import torch_npu
    out,hi,lo,*_=torch_npu.npu_fusion_attention_v2(q,k,v,q.size(1),'BNSD',
        pse=b,atten_mask=mask,scale=q.size(-1)**-.5,keep_prob=1.,inner_precise=2,pse_type=kind)
    return out,hi,lo

class AddBiasGrad(t.autograd.Function):
    @staticmethod
    def forward(ctx,out,b,q,k,v,keep,hi,lo,block):
        ctx.save_for_backward(q,k,v,b,keep,out,hi,lo)
        ctx.block=block
        return out
    @staticmethod
    def backward(ctx,up):
        if t.is_grad_enabled():raise RuntimeError('single reverse only')
        q,k,v,b,keep,out,hi,lo=ctx.saved_tensors
        # V2 BNSD: first statistic lane, checked against an independent reconstruction.
        db=reverse(q,k,v,b,keep,out,hi[...,:1],lo[...,:1],up,ctx.block,only_bias=True)
        return up,db,None,None,None,None,None,None,None

def join(q,k,v,b,keep,plan,block):
    mask,empty=plan
    y,hi,lo=raw(q,k,v,b.detach(),mask)
    out=y.masked_fill(empty,0.)
    if b.requires_grad and t.is_grad_enabled():
        if not block:raise ValueError('no validated offset gradient')
        return AddBiasGrad.apply(out,b,q.detach(),k.detach(),v.detach(),keep,hi,lo,block)
    return out

def restored(block):
    return lambda q,k,v,b,keep:join(q,k,v,b,keep,prep(keep,q.size(-2)),block)
def stats(a,plan):
    mask,empty=plan
    out,hi,lo=raw(*a[:4],mask)
    x=a.on('cpu',t.float64)
    s=scores(*[x[i]for i in (0,1,3)]).masked_fill(mask.cpu(),-t.inf)
    m=s.amax(-1,keepdim=True);mass=(s-m).exp().sum(-1,keepdim=True)
    return dict(mask=stamp(mask),empty=stamp(empty),hi=stamp(hi),lo=stamp(lo),
        maxima=diff(hi[...,:1],m,1e-5,1e-5),mass=diff(lo[...,:1],mass,1e-4,1e-5))
def memory(jobs,wait):
    result={}
    for key,f in jobs.items():
        wait();a=t.npu.memory_allocated();t.npu.reset_peak_memory_stats()
        r=f();wait();high=t.npu.max_memory_allocated()-a;held=t.npu.memory_allocated()-a
        del r;wait()
        result[key]=[high,held,t.npu.memory_allocated()-a]
    return result
def reference(a):
    return run(explicit,a.on('cpu',t.float64))
def train(fn,a):return lambda:run(fn,a)

def wider_probe(a,goal):
    # No request for a dpse result. Contrast two actual scalings.
    plan=prep(a.keep,a.q.size(2))
    def method(q,k,v,b,g):
        return raw(q,k,v,b,plan[0],1)[0].masked_fill(plan[1],0.)
    other=run(method,a,'train')
    b1=a.on('cpu',t.float64)
    expected=reference(b1._replace(b=b1.b*(a.q.size(-1)**-.5)))
    return dict(correct=check(other,expected[:4]),different=diff(other[0],goal[0],None))
def units(root,dev,wait,seed):
    assert dev!='cpu'
    cases={};watch={}
    for i,(n,h,d,mode)in enumerate([(64,2,64,'holes'),(64,2,64,'empty'),(64,2,64,'none'),
                                    (64,2,64,'sharp'),(77,2,32,'late'),(96,4,32,'prefix')]):
        a=example(3,h,n,n,d,mode).on(dev,t.float32)
        goal=reference(a);m=prep(a.keep,n)
        route=restored(17)
        tol=.001 if mode=='sharp'else 2e-5
        result=run(route,a)
        r=dict(input=a.describe(),errors=check(result,goal,tol),stat=stats(a,m),
               frozen=check(run(restored(0),a,'train'),goal[:4],tol))
        if mode in ('empty','none'):
            for v in result[:4]:assert int(v[-1].count_nonzero().item())==0
        if i==0:
            r['scale']=wider_probe(a,goal)
            try:run(restored(0),a)
            except ValueError as e:r['denied']=str(e)
            else:raise AssertionError
        cases[mode]=r
        print(mode,r['errors'],flush=True)
        if mode=='empty':
            watch.update(full=train(route,a),fixed=lambda a=a:run(restored(0),a,'train'),
                         mask=lambda a=a:prep(a.keep,a.q.size(2)),front=lambda a=a,m=m:raw(*a[:4],m[0]))
            snapshots=saved(route,a)
    for f in watch.values():f()
    wait()
    return dict(cases=cases,saved=snapshots,events=profile(watch,root/'trace',3,seed))
if __name__=='__main__':serial(units)
