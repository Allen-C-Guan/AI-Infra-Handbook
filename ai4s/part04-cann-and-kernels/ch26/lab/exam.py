"""Check the issued chapter 10 evidence, not a second invocation of the tested kernel."""
from ops import *
from direct import snapshot

def catalogue():
    path=Path(__file__).with_name('fixtures10.json')
    assert sha(path.read_bytes())=='44db24f2109f0a0d6d610a12990348eef6d21c0031db96313df55a2612edd783'
    return load(path)

def caught(fn):
    try:fn()
    except (ValueError,IndexError,TypeError,RuntimeError,OverflowError)as e:
        return [type(e).__name__,str(e).splitlines()[0][:160]]
    raise AssertionError('invalid input accepted')

def tensor_case(a,dev,strided=False,dtype=t.float32):
    c=a['c']
    def create(name):return t.tensor(a[name],dtype=dtype).reshape(-1,c).to(dev)
    x=create('x')
    if strided:
        raw=t.full((len(x),c*2+1),909.,device=dev,dtype=dtype)
        raw[:,1::2].copy_(x)
        x=raw[:,1::2]
    return x.requires_grad_(),t.tensor(a['ptr'],dtype=t.long),create('upstream'),create('direction')
def full_case(a,dev,strided=False,dtype=t.float32):
    x,p,g,v=tensor_case(a,dev,strided,dtype)
    old=x._version,p._version
    y,path=dispatch(x,p,split=True,rotate=True)
    assert y.is_contiguous()and y.storage_offset()==0 and not t._C._is_alias_of(x,y)
    dx=t.autograd.grad(y,x,g,retain_graph=True)[0]
    loss=y.square().sum()/2
    u=t.autograd.grad(loss,x,create_graph=True)[0]
    hv=t.autograd.grad(u,x,v)[0]
    assert old==(x._version,p._version)
    for k,z in dict(x=x,y=y,dx=dx,loss_gradient=u,hvp=hv).items():
        want=t.tensor(a[k],dtype=dtype).reshape(-1,a['c'])
        assert t.equal(z.detach().cpu(),want),(a['name'],k)
    assert loss.item()==a['half_squared']
    out2,_=dispatch(-x,p,split=True)
    assert t.equal(out2.detach().cpu(),-y.detach().cpu()) and not t._C._is_alias_of(out2,y)
    return dict(source=stamp(x),route=path,loss=loss.item(),outputs=[digest(z)for z in (y,dx,u,hv)])
def rejected(dev):
    x=t.ones(3,2,device=dev);p=t.tensor([0,1,3],dtype=t.long)
    bad={'no_ptr':(x,p[:0]),'short':(x,t.tensor([0,1,2])),'nonzero':(x,t.tensor([1,2,3])),
        'backward':(x,t.tensor([0,2,1,3])),'negative':(x,t.tensor([0,-1,3])),
        'wrap':(x,t.tensor([0,2**32+1,3])),'minmax':(x,t.tensor([0,-2**63,2**63-1,3])),
        'ptype':(x,p.int()),'dtype':(x.half(),p),'rank':(x,p[None]),
        'values':(x[:,0],p),'channels':(x[:,:0],p),'norows':(x,t.tensor([0]))}
    failures={k:caught(lambda:dispatch(v,j))for k,(v,j)in bad.items()}
    valid=list(boundaries('skew'))
    v=t.ones(140,37,device=dev)
    mis=v.new_ones(5181)[1:].view(140,37)
    for k,q in [('offset',lambda:push(mis,valid,0,-1,False,4)),
                ('order',lambda:push(v,[0,1,2,4,2,3,9,10,140],4,-1,True,4)),
                ('packed',lambda:push(v,valid,5,5,True,4)),
                ('cut',lambda:push(v,valid,4,0,True,4)),
                ('oversize',lambda:push(v,valid[:6]+[2**32+1,138,140],4,5,False,1)),
                ('mode',lambda:push(v,valid,2**32,-1,False,16)),
                ('negative_limit',lambda:dispatch(v,valid,workspace=-1))]:
        failures[k]=caught(q)
    out,route=dispatch(mis,valid,split=True,workspace=591)
    assert route=='copy+tree' and t.equal(out.cpu()[:,0],t.tensor(PATTERNS['skew'],dtype=t.float32))
    return failures
def derivatives(dev):
    a=catalogue()[-1]
    x,p,g,v=tensor_case(a,dev)
    z=x.detach()
    results={}
    p0=list(a['ptr'])
    for mode in range(6):
        q=Plan(p0,mode,5 if mode!=5 else -1,mode!=5)
        y=push(x,*q.config)
        # Analytical check in both directions without reusing an output as a reference.
        grad=t.autograd.grad(y,x,g,retain_graph=True)[0]
        slope=(grad.cpu().double()*v.cpu().double()).sum().item()
        yy=[push(z+step*v,*q.config).cpu().double()for step in (-.125,.125)]
        numerical=((yy[1]-yy[0])*g.cpu().double()).sum().item()/.25
        first=t.autograd.grad(y.square().sum()/2,x,create_graph=True)[0]
        second=t.autograd.grad(first,x,v)[0]
        assert slope==numerical and t.equal(second.cpu(),t.tensor(a['hvp'],dtype=t.float32))
        results[PIPE[mode]]=dict(slope=slope,finite=numerical,hvp=digest(second))
    p1=list(a['ptr'])
    y=push(x,p1,4,-1,False,16)
    p1[1]=1
    gd=t.autograd.grad(y,x,g)[0]
    assert t.equal(gd.cpu(),t.tensor(a['dx'],dtype=t.float32))
    y2=push(x,p1,4,-1,False,16)
    assert not t.equal(y.cpu(),y2.cpu())
    return dict(results=results,previous=digest(y),next=digest(y2),grad=digest(gd))
def test_op(op,args):
    report=t.library.opcheck(op,args,raise_exception=False)
    return {k:v if type(v)==str else [type(v).__name__,str(v).splitlines()[0][:211]]for k,v in report.items()}
def main(root,dev,wait,seed):
    rep={}
    if dev!='cpu':rep.update(bridge=load_bridge(sys.argv[3]),build=snapshot(sys.argv[3]))
    fixture={}
    for a in catalogue():
        for dt in ([t.float32,t.float64]if dev=='cpu'else[t.float32]):
            for view in (False,True):
                key=f"{a['name']}/{dt}/{int(view)}"
                print('fixture',key,flush=True)
                fixture[key]=full_case(a,dev,view,dt)
    failed=rejected(dev)
    deduce=derivatives(dev)
    x,_,dy,_=tensor_case(catalogue()[-1],dev)
    p=Plan(boundaries('skew'),4,5,True)
    checks=dict(reduce=test_op(push,(x,*p.config)),pull=test_op(pull,(dy.requires_grad_(),p.ptr,16)))
    keys=['CPU','PrivateUse1','Meta','Autograd','AutogradPrivateUse1','CompositeImplicitAutograd']
    def has(name,k):return t._C._dispatch_has_kernel_for_dispatch_key(name,k)
    table={name:{k:has(name,k)for k in keys}for name in ('recv26::reduce','recv26::pull',
        'aten::index_add_','aten::scatter_add_','aten::segment_reduce','aten::_segment_reduce_backward')}
    return dict(**rep,fixtures=fixture,errors=failed,derivatives=deduce,checks=checks,table=table)
if __name__=='__main__':serial(main)
