"""Separate no-grad inference, differentiating through a weight producer and preparation stages."""
from alternatives import *
def assembly(q,z):
    x,s,d,w,h=q;n=len(x)
    codes=n*d+s;order=codes.argsort(stable=True);keys=codes[order]
    unique,g=keys.unique_consecutive(return_inverse=True)
    a=values(w,z)
    jobs={'key':lambda:n*d+s,'sort':lambda:t.argsort(codes,stable=True),
          'compact':lambda:t.unique_consecutive(keys,return_inverse=True),
          'take':lambda:codes.index_select(0,order),'locate':lambda:(unique//n,unique%n),
          'map':lambda:invert(order,g),'ptr':lambda:rowptr(z.row,n),
          'values':lambda:values(w,z),'plan':lambda:plan(s,d,n),
          'transpose':lambda:transpose(z)}
    if x.device.type=='cpu':jobs['object']=lambda:matrix(z,a)
    return jobs

def implementation(q,api,mode,table=None,rev=None):
    if mode in ('row','view','mixed'):
        def edge(x,w):return edges(x,q.s,q.d,w,mode)
        return edge
    if mode=='full':
        return lambda x,w:product(x,w,plan(q.s,q.d,len(x)),api)
    if mode=='update':return lambda x,w:product(x,w,table,api)
    if mode=='checked':return lambda x,w:checked(x,w,table)
    if mode=='sampled':return lambda x,w:sampled(x,w,table,rev)
    if mode=='sample_now':return lambda x,w:sampled(x,w,table,transpose(table))
    if mode=='static':
        f=fixed(q.w,table,api)
        def apply(x,w):
            if w is not q.w:raise ValueError('static operator received an unbound tensor')
            return f(x)
        return apply
    raise ValueError(mode)
def train(fn,q):
    # w = theta * scale + bias. The gradient is returned to raw theta positions.
    x=q.x.detach().requires_grad_()
    theta=q.w.detach().requires_grad_()
    w=theta*.5+.25
    y=fn(x,w)
    return y,*t.autograd.grad(y,(x,theta),q.dy)
def upstream(q):
    y,dx,dw=gold(q._replace(w=q.w*.5+.25))
    return y,dx,dw*.5

def cost(api,n,f,seed,dev,wait):
    host=mesh(n,f)
    truth=gold(host);full_truth=upstream(host)
    q=host.on(dev);z=plan(q.s,q.d,n)
    audit(Table(*(v.cpu()for v in z)),host)
    rev=transpose(z)
    check(rev,transpose(plan(host.s,host.d,n)))
    names=['view','row','mixed','static','update','full']
    if api=='csr':names+=['checked','sampled','sample_now']
    raw={k:implementation(q,api,k,z,rev)for k in names}
    infer={k:(lambda fn=fn:fn(q.x,q.w))for k,fn in raw.items()}
    both={k:(lambda fn=fn:train(fn,q))for k,fn in raw.items()if k!='static'}
    fw={};bwd={}
    for k,fn in raw.items():
        check(infer[k](),truth[0]);wait()
        if k=='static':continue
        check(both[k](),full_truth)
        g=q.x.detach().requires_grad_();p=q.w.detach().requires_grad_()
        def forward(fn=fn,g=g,p=p):return fn(g,p*.5+.25)
        y=forward();wait()
        fw[k]=forward
        bwd[k]=lambda y=y,g=g,p=p:t.autograd.grad(y,(g,p),q.dy,retain_graph=True)
        check(bwd[k](),full_truth[1:])
    jobs=assembly(q,z)
    jobs['fixed_setup']=lambda:fixed(q.w,plan(q.s,q.d,n),api)
    metrics={}
    for j,(tag,ops)in enumerate([('setup',jobs),('infer',infer),('fw',fw),('bwd',bwd),('train',both)]):
        times=metrics[tag]=timing(ops,wait,seed+j,21)
        print('COST',api,n,tag,{k:round(v,2) for k,v in times['median'].items()},flush=True)
    return dict(inputs=host.stamp(),u=len(z.col),result=[info(v)for v in full_truth],times=metrics)
def main(folder,seed,api):
    root=Path(folder).resolve();root.mkdir()
    dev,wait,m=setup(api!='csr')
    if api!='csr':
        from routes import backend
        _,m['files']=backend(api)
    tests=[(128,37),(1024,37),(4096,37)]if api=='csr'else[(1024,37),(4096,37),(16384,37),(65536,64)]
    if seed%2==0:tests.reverse()
    result=dict(about=m,api=api,seed=seed,cases={})
    for i,(n,f)in enumerate(tests):
        v=result['cases'][str(n)]=cost(api,n,f,seed+10*i,dev,wait)
        save(root/(str(n)+'.json'),v)
    save(root/'sequence.json',result)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),sys.argv[3])
