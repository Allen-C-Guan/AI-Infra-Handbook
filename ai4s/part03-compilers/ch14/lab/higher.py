"""Force and residual fitting. Never use a single loss as the mixed derivative oracle."""
from subject import *
from torch._dynamo.backends.registry import lookup_backend
from torch._dynamo.backends.common import aot_autograd
from torch._functorch.aot_autograd import make_boxed_func
from torch._functorch.partitioners import default_partition

def energy(z,p):return (p[0]*z**3+p[1]*z**2).sum()
def explicit(z,p):return -3*p[0]*z.square()-2*p[1]*z
def transformed(z,p):return -t.func.grad(energy,0)(z,p)
def imperative(z,p):return -t.autograd.grad(energy(z,p),z,create_graph=True)[0]
def fit(f):
    target=f.new_tensor([1.,-1.])
    return .5*(f-target).square().sum()
def compiled_force(z,p):return fit(transformed(z,p))
def inside(z,p):return fit(imperative(z,p))
def known(z,p):return fit(explicit(z,p))
def residual(z,p):
    def point(x):
        def u(v):return p[0]*v**3+p[1]*v
        return t.func.grad(t.func.grad(u))(x)+u(x)
    return t.vmap(point)(z).square().mean()

class Hidden(t.autograd.Function):
    """Intentional negative: an intermediate of forward silently loses history."""
    @staticmethod
    def forward(ctx,z,p):
        ctx.save_for_backward(z,p,3*p[0]*z**2)
        return energy(z,p)
    @staticmethod
    def backward(ctx,g):
        z,p,m=ctx.saved_tensors
        return g*(m+2*p[1]*z),g*t.stack([(z**3).sum(),(z**2).sum()])
class Restored(t.autograd.Function):
    @staticmethod
    def forward(ctx,z,p):
        ctx.save_for_backward(z,p)
        return energy(z,p)
    @staticmethod
    def backward(ctx,g):
        z,p=ctx.saved_tensors
        return g*(3*p[0]*z**2+2*p[1]*z),g*t.stack([(z**3).sum(),(z**2).sum()])
def oracle(z,p,which='force'):
    a,b=p
    if which=='residual':
        rows=[(x**3+6*x,x) for x in z]
        f=[a*u+b*v for u,v in rows];delta=f
    else:
        rows=[(-3*x*x,-2*x)for x in z]
        f=[a*u+b*v for u,v in rows];delta=[f[0]-1,f[1]+1]
    assert len(z)==2
    return dict(values=f,loss=.5*sum(x*x for x in delta),gradient=[sum(d*w[k]for d,w in zip(delta,rows))for k in range(2)])
def sample():
    return t.tensor([-1.,2.],requires_grad=True),t.tensor([.5,2.],requires_grad=True)
def standalone():
    out={}
    for fn in (Hidden,Restored):
        x,p=sample()
        y=fn.apply(x,p)
        gx,gp=t.autograd.grad(y,(x,p),create_graph=True)
        loss=fit(-gx)
        dp,=t.autograd.grad(loss,p)
        xs=[z.detach().double().requires_grad_()for z in sample()]
        checks=[op(fn.apply,tuple(xs),raise_exception=False)for op in [t.autograd.gradcheck,t.autograd.gradgradcheck]]
        out[fn.__name__]=dict(energy=y.item(),force=(-gx).tolist(),gp=gp.tolist(),loss=loss.item(),gradient=dp.tolist(),checks=checks)
    return out
def challenge(mode,path,full=True):
    t._dynamo.reset()
    d=dict(graphs=[],calls=[],steps=[])
    def log(tag,gm):
        d['graphs'].append(dict(kind=tag,**graph(gm)))
    def record(name):
        def cc(gm,args):
            log(name,gm)
            def call(*xs):
                d['calls'].append(name)
                return gm.forward(*xs)
            return make_boxed_func(call)
        return cc
    def split(gm,*args,**kwargs):
        log('joint',gm)
        return default_partition(gm,*args,**kwargs)
    def backend(gm,inputs):
        log('dynamo',gm)
        if mode=='capture':f=gm.forward
        elif mode=='aot':f=aot_autograd(fw_compiler=record('fw'),bw_compiler=record('bw'),partition_fn=split)(gm,inputs)
        else:f=lookup_backend('inductor')(gm,inputs)
        def enter(*args):
            d['calls'].append('outer')
            return f(*args)
        return enter
    original=dict(ordinary=energy,inside=inside,outer=energy,transformed=compiled_force,
        explicit=known,small=fit,residual=residual,hidden=Hidden.apply,rebuild=Restored.apply)[path]
    fn=original if mode=='eager'else t.compile(original,backend=backend,fullgraph=full,dynamic=False)
    z,p=sample()
    def step(s):
        d['stage']=s
        d['steps'].append(s)
    try:
        if path=='small':
            step('eager-force');f=imperative(z,p)
            d['force']=f.tolist();step('compiled-loss');y=fn(f)
        else:
            step('model')
            y=fn(z,p)
            if path in ('outer','hidden','rebuild'):
                step('force')
                f=-t.autograd.grad(y,z,create_graph=True)[0];d['force']=f.tolist()
                step('loss');y=fit(f)
        d['loss']=y.item();step('train')
        dp,=t.autograd.grad(y,p)
        d['gradient']=dp.tolist();step('done')
    except Exception as e:d['error']=error(e)
    return d
def main(out,lower):
    t.set_num_threads(1);t.manual_seed(14)
    os.environ['TORCHINDUCTOR_CACHE_DIR']=str(out.parent/'cache-higher')
    data=dict(custom=standalone(),matrix={})
    for k in ('ordinary','inside','outer','transformed','explicit','small','residual','hidden','rebuild','allow_break'):
        modes=['eager','capture','aot']+(['inductor']if lower else [])
        z=data['matrix'][k]={}
        for mode in modes:
            r=z[mode]=challenge(mode,'inside' if k=='allow_break' else k,k!='allow_break')
            print(k,mode,r['stage'],r.get('gradient'),r.get('error',{}).get('reason','')[:98],flush=True)
    dump(out,data)
if __name__=='__main__':main(Path(sys.argv[1]).resolve(),'--lower'in sys.argv)
