"""The receiver owns the edges. Exchange one source vector per peer, or one per edge."""
from world import *
groups=[[40,10,20],[50,30]]
features={10:1.,20:2.,30:4.,40:8.,50:16.}
feedback={10:2.,20:1.,30:-1.,40:3.,50:4.}
edges=[(30,40,2),(30,10,1),(50,40,-1),(10,20,3),
       (10,50,2),(10,30,-1),(20,50,4),(40,50,1),(30,50,2)]
def plan(side,reuse):
    local=groups[side]
    jobs=[(s,d,k)for s,d,k in edges if d in local]
    remote=[s for s,d,k in jobs if s not in local]
    if reuse:remote=list(dict.fromkeys(remote))
    read=[]
    occurrence=0
    for s,d,k in jobs:
        if s in local:r=local.index(s)
        elif reuse:r=len(local)+remote.index(s)
        else:r=len(local)+occurrence;occurrence+=1
        read.append((r,local.index(d),k))
    return dict(own=local,recv=remote,jobs=jobs,read=read)
def answer():
    y={i:0. for i in features};grad=y.copy()
    for s,d,k in edges:
        y[d]+=k*features[s]
        grad[s]+=k*feedback[d]
    return y,grad

class Swap(t.autograd.Function):
    @staticmethod
    def forward(ctx,x,source,target):
        ctx.source=source;ctx.target=target
        output=x.new_empty((sum(target),x.shape[1]))
        dist.all_to_all_single(output,x.contiguous(),target,source)
        return output
    @staticmethod
    def backward(ctx,dy):
        value=dy.new_empty((sum(ctx.source),dy.shape[1]))
        dist.all_to_all_single(value,dy.contiguous(),ctx.source,ctx.target)
        return value,None,None

def execute(side,dev,reuse,stale=False,backend='single'):
    own=plan(side,reuse)
    send=plan(1-side,reuse)['recv'][:]
    if stale:send.reverse()
    idx=[own['own'].index(s)for s in send]
    first=[0,0];last=[0,0]
    first[1-side]=len(idx);last[1-side]=len(own['recv'])
    def data(rows):return t.tensor(rows,device=dev,dtype=t.long)
    def select(tab):return t.tensor([[tab[k]]for k in own['own']])
    x=select(features).to(dev).requires_grad_()
    if backend=='library':
        from physicsnemo.distributed import indexed_all_to_all_v
        take=[data([]),data([])];take[1-side]=data(idx)
        sizes=[[0,len(plan(1,reuse)['recv'])],[len(plan(0,reuse)['recv']),0]]
        ghost=indexed_all_to_all_v(x,take,sizes,dim=0)
    else:ghost=Swap.apply(x.index_select(0,data(idx)),first,last)
    table=t.cat((x,ghost))
    src,dst,w=zip(*own['read'])
    msg=table.index_select(0,data(src))*t.tensor(w,dtype=x.dtype,device=dev)[:,None]
    y=t.zeros_like(x).index_add_(0,data(dst),msg)
    dx,=t.autograd.grad(y,x,select(feedback).to(dev))
    result,grad=answer()
    if not stale:
        equal(y,select(result));equal(dx,select(grad))
    return dict(plan=own,send=send,index=idx,send_lengths=first,recv_lengths=last,
            ghost=ghost.cpu().ravel().tolist(),output=y.cpu().ravel().tolist(),dx=dx.cpu().ravel().tolist(),
            gap=[(y.cpu()-select(result)).abs().max().item(),(dx.cpu()-select(grad)).abs().max().item()])
def run(i,n,dev,p,seed,sync):
    assert n==2
    modes={}
    for key,reuse,stale in [('edge',False,False),('once',True,False),('stale',True,True)]:
        modes[key]=execute(i,dev,reuse,stale)
    source=None
    paths={}
    routes=['single']
    if '--library'in sys.argv:
        import physicsnemo.distributed as pkg
        from importlib.metadata import version
        root=Path(pkg.__file__).parent
        source=dict(version=version('nvidia-physicsnemo'),autograd=sha((root/'autograd.py').read_bytes()),
              utils=sha((root/'utils.py').read_bytes()))
        routes.append('library')
    for tag in routes:
        try:
            with t.autograd.profiler.profile(use_kineto=False)as prof:
                res=execute(i,dev,True,False,tag);sync()
            assert res==modes['once']
            if tag=='library':modes[tag]=res
            paths[tag]=[e.name for e in prof.function_events if any(a in e.name.lower()
                for a in ('hccl','alltoall','all_to_all','index_add','indexedall'))]
        except RuntimeError as e:
            if (tag!='library'or dev!='cpu'or 'gloo does not support alltoall'not in str(e).lower()):raise
            modes[tag]=dict(failure=str(e)[:250])
    return dict(modes=modes,library=source,paths=paths)
if __name__=='__main__':trial(run)
