"""Plan construction is separate from applying a plan to a new payload."""
from shared import *

class Plan(NamedTuple):
    s:t.Tensor
    d:t.Tensor
    p:t.Tensor|None
    inv:t.Tensor|None

def plan(s,d,mode):
    if mode=='raw':return Plan(s,d,None,None)
    if mode not in ('src','dst','local'):raise ValueError(mode)
    u=d if mode=='dst' else s
    if mode=='local':
        assert len(s)%256==0
        a=u.reshape(-1,256)
        local=t.argsort(a,dim=1,stable=True)
        p=(local+t.arange(len(a),device=u.device)[:,None]*256).flatten()
    else:p=t.argsort(u,stable=True)
    inv=t.empty_like(p)
    inv.scatter_(0,p,t.arange(len(p),device=u.device))
    return Plan(s.index_select(0,p),d.index_select(0,p),p,inv)

def apply(q,r,keep=False,primitive='row'):
    w=q.w if r.p is None else q.w.index_select(0,r.p)
    if primitive=='row':
        m=q.x.index_select(0,r.s)*w
        y=t.zeros_like(q.x).index_add_(0,r.d,m)
    elif primitive=='view':
        s=r.s[:,None].expand(-1,q.x.size(1))
        d=r.d[:,None].expand_as(s)
        m=q.x.gather(0,s)*w
        y=t.zeros_like(q.x).scatter_add_(0,d,m)
    else:raise ValueError(primitive)
    if not keep:return (y,)
    return y,m if r.inv is None else m.index_select(0,r.inv)

def adj(q,out,retain=False):
    return t.autograd.grad(out,(q.x,q.w),(q.dy,q.dm)[:len(out)],retain_graph=retain)
def train(q,r,keep=False,primitive='row'):
    out=apply(q,r,keep,primitive)
    return (*out,*adj(q,out))

def local_restored(q,r):
    """Stage only source rows in an alternative order. Keep the destination sequence."""
    x=q.x.index_select(0,r.s)
    back=x.index_select(0,r.inv)
    return t.zeros_like(q.x).index_add_(0,q.d,back*q.w)
def explicit(q,r):
    """Forward and two independent upstream gradients in reordered coordinates."""
    m=q.x.index_select(0,r.s)*q.w.index_select(0,r.p)
    y=t.zeros_like(q.x).index_add_(0,r.d,m)
    a=q.dy.index_select(0,r.d)+q.dm.index_select(0,r.p)
    dx=t.zeros_like(q.x).index_add_(0,r.s,a*q.w.index_select(0,r.p))
    dw=(a*q.x.index_select(0,r.s)).sum(1,keepdim=True)
    return y,m.index_select(0,r.inv),dx,dw.index_select(0,r.inv)

def stats(k,packet=256):
    assert k.numel()%packet==0
    x=k.cpu().numpy().reshape(-1,packet)
    a=np.sort(x,axis=1)
    return dict(unique=int((a[:,1:]!=a[:,:-1]).sum()+len(x)),
        span=int((a[:,-1]-a[:,0]+1).sum()),runs=int((x[:,1:]!=x[:,:-1]).sum()+len(x)),
        groups=len(x),size=packet)

def trace(root,seed):
    dev,wait,about=setup(True)
    q=to(generate(),dev);g=inputs(q)
    jobs={}
    for name in ('raw','src','dst','local'):
        r=plan(q.s,q.d,name)
        if name!='raw':jobs['build_'+name]=lambda k=name:plan(q.s,q.d,k)
        jobs['y_'+name]=lambda p=r:apply(q,p)
        jobs['full_'+name]=lambda p=r:train(g,p,True)
        if name=='src':
            src=r
            jobs['restore']=lambda:local_restored(q,src)
    jobs['view']=lambda:train(g,src,True,'view')
    for f in jobs.values():f();wait()
    data=profile(jobs,root/'raw',n=3,seed=seed)
    for u in data['windows'][:len(jobs)]:print(u['case'],[r['Type']for r in u['tasks']],flush=True)
    save(root/'trace.json',dict(about=about,**data))
if __name__=='__main__':
    root=Path(sys.argv[1]).resolve();root.mkdir()
    trace(root,int(sys.argv[2]))
