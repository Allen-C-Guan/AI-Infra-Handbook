"""Compare identical user layouts. Split clocks are separate requests, not additive."""
from ascend import *

def as_caller(a):
    # Tensors are provided by the caller and already on device.
    return Example(*[x.transpose(1,2).contiguous()for x in a[:3]],a.b.permute(0,2,3,1).contiguous(),
                  a.keep,a.upstream.transpose(1,2).contiguous())
def project(q,k,v,b):
    return (*(x.transpose(1,2).contiguous()for x in (q,k,v)),b.permute(0,3,1,2).contiguous())
def deliver(fn,x,goal):
    def layer(q,k,v,b,mask):
        return fn(*project(q,k,v,b),mask).transpose(1,2).contiguous()
    return tuple(y.contiguous()for y in run(layer,x,goal))
def outside(fn,x,goal):
    return lambda:deliver(fn,x,goal)
def phases(a,wait,seed):
    # Include output repacking for the actual caller separately below.
    n=a.q.size(2)
    m=prep(a.keep,n)
    functions={'sdpa':sdpa,'explicit':explicit,'repair32':restored(32),'repair96':restored(96)}
    functions['resident']=lambda q,k,v,b,g:join(q,k,v,b,g,m,32)
    def begin(f):
        inputs=[x.detach().requires_grad_()for x in a[:4]]
        return f(*inputs,a.keep),inputs
    def forward(fn):return lambda:begin(fn)
    jobs={key:forward(fn)for key,fn in functions.items()}
    jobs.update(table=lambda:combine_bias(a.b,a.keep),mask=lambda:prep(a.keep,n),
                kernel=lambda:raw(*a[:4],m[0]))
    stats=timing(jobs,wait,seed,19);memplan=memory(jobs,wait)
    state=[]
    def make(k):
        state.clear()
        state.extend(begin(functions[k]))
    def backward():
        return t.autograd.grad(state[0],state[1],a.upstream)
    reference_grads=reference(a)[1:]
    for k in functions:
        make(k)
        check(backward(),reference_grads,.0001)
    bw=timing({k:backward for k in functions},wait,seed+1,19,prepare=make)
    return dict(front=stats,front_memory=memplan,reverse=bw)
def main(root,dev,wait,seed):
    cases={};watch={}
    assert dev!='cpu'
    for n in (96,160):
        a=example(n,4,n,n,32,'empty',seed=99).on(dev,t.float32)
        x=as_caller(a)
        result=dict(inputs=[stamp(v)for v in x],ready=[stamp(v)for v in a])
        result['stages']=phases(a,wait,seed+n)
        m=prep(a.keep,n)
        resident=lambda q,k,v,b,g,m=m:join(q,k,v,b,g,m,32)
        checks={};clocks={};peaks={}
        gold=caller_grad(reference(a))
        funcs=dict(explicit=explicit,sdpa=sdpa,repair32=restored(32),repair96=restored(96),resident=resident)
        for goal in ('train','learn'):
            jobs={k:outside(fn,x,goal)for k,fn in funcs.items()
                  if not (goal=='train'and k=='repair96')}
            qt={}
            for k,f in jobs.items():
                ys=f()
                assert all(u.is_contiguous()for u in ys)
                qt[k]=check(ys,gold[:len(ys)],.0001)
            del ys
            checks[goal]=qt
            clocks[goal]=timing(jobs,wait,seed+2*n,21)
            peaks[goal]=memory(jobs,wait)
            if n==96 and goal=='learn':
                watch={k:jobs[k]for k in ('sdpa','repair32','resident')}
        result.update(checks=checks,times=clocks,memory=peaks,prepaid=[stamp(u)for u in m])
        cases[n]=result
        print('outside',n,clocks['train']['median'],clocks['learn']['median'],flush=True)
    return dict(cases=cases,events=profile(watch,root/'trace',2,seed))

def caller_grad(values):
    return (*(x.transpose(1,2).contiguous()for x in values[:4]),values[4].permute(0,2,3,1).contiguous())
if __name__=='__main__':serial(main)
