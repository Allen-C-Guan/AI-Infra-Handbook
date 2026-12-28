"""Hold the schema and forward fixed; change one of three pullbacks."""
from trials import *
lib.define('fan(Tensor dy, int[] ptr, int teams) -> Tensor')
fan=t.ops.recv26.fan.default
lib.impl('fan',cpu_pull,'CPU')
t.library.register_fake('recv26::fan',fake_pull)
t.library.register_autograd('recv26::fan',grad_pull,setup_context=save_pull)
def open_fan(folder):
    root=Path(folder).resolve()
    v=load_bridge(root)
    t.ops.load_library(str(root/'fan_bridge.so'))
    logs={}
    for c in ('Ascend910B1','Ascend950PR_9599'):
        logs[c]=[s for s in (root/'fan'/(c+'.log')).read_text(errors='replace').splitlines()if s.startswith('FAN ')]
        assert logs[c]==['FAN '+str(j)+' 15540'for j in range(3)]
    return dict(bridge=v,hashes={f:sha((root/f).read_bytes())for f in ('fan-3510.so','fan-2201.so','fan_bridge.so')},twin=logs)

class Boundary(t.autograd.Function):
    @staticmethod
    def forward(ctx,x,ids,ptr,method):
        ctx.ptr=tuple(ptr);ctx.method=method
        ctx.save_for_backward(ids)
        return push(x,ptr,5,-1,False,16)
    @staticmethod
    def backward(ctx,g):
        ids,=ctx.saved_tensors
        if ctx.method=='take':v=g.index_select(0,ids)
        else:v=(fan if ctx.method=='fan'else pull)(tight(g),ctx.ptr,16)
        return v,None,None,None
def options(p,d):
    # A trusted, pre-generated pair of host offsets and device indices used by the tests.
    return {k:lambda x,k=k:Boundary.apply(x,d,p,k)for k in ('line','fan','take')}

def main(root,dev,wait,seed):
    libinfo=open_fan(sys.argv[3])
    assert dev!='cpu'
    rows={};watch={}
    for j,(name,copies)in enumerate([('skew',1),('skew',512),('skew',2048),('even',2048),('hot',2048)]):
        a,gold=fill(dev,name,copies,3);x,d,g=a[:3];p=boundaries(name)
        funcs=options(p,d)
        funcs['matrix']=native(a)['matrix']
        funcs['registered']=wrap(Plan(p,5))
        z=jobs(funcs,a)['train']
        single=dict(line=lambda:pull(g,p,16),fan=lambda:fan(g,p,16),take=lambda:g.index_select(0,d))
        for k,fn in single.items():verify(fn(),gold[1:])
        for k,fn in z.items():verify(fn(),gold)
        times=timing(z,wait,seed+j,31)
        costs=timing(single,wait,seed+7+j,31)
        gradient={}
        for k,fn in funcs.items():
            u=x.detach().requires_grad_()
            loss=fn(u).square().sum()/2
            v=t.autograd.grad(loss,u,create_graph=True)[0]
            hv=t.autograd.grad(v,u,x)[0]
            want=gold[0].index_select(0,d.cpu())
            verify((v,hv),(want,want))
            gradient[k]=digest(hv)
        rows[f'{name}_{copies}']=dict(times=times,standalone=costs,hvp=gradient,inputs=[digest(q)for q in a])
        print('fan',name,copies,costs['median'],times['median'],flush=True)
        if name=='skew' and copies==2048:watch.update(z)
    return dict(about_fan=libinfo,cases=rows,events=profile(watch,root/'trace',5,seed))
if __name__=='__main__':serial(main)
