"""Capture is tested separately from numerical correctness and crossing a derivative boundary."""
import sys
import torch as t
from oracle import start,transpose,trajectory,write
from eager import step,loop
from torchscan import explicit

class Export(t.nn.Module):
    def __init__(self,kind,n=16):
        super().__init__()
        self.kind=kind
        self.n=n
    def forward(self,x,a):
        if self.kind=='scan':return explicit(x,a.expand(self.n))[0]
        return loop(x,a,self.n)

def program(mod,args):
    ep=t.export.export(mod,args,strict=True)
    def describe(m):
        return dict(code=m.code,ops=[str(z.target)for z in m.graph.nodes if z.op=='call_function'])
    return dict(modules={k:describe(m)for k,m in ep.graph_module.named_modules()if isinstance(m,t.fx.GraphModule)},
       outputs=[x.tolist()for x in t.utils._pytree.tree_leaves(ep.module()(*args))])
def dynamic(x,a,target):
    i=0
    while i<4 and x[2]<target:
        i+=1;x=step(x,a)
    return x,i
class While(t.nn.Module):
    def forward(self,x,a,target):
        def cond(state,i):
            return (i<4)&(state[2]<target)
        def body(state,i):
            return step(state,a),i+1
        return t.while_loop(cond,body,(x,t.zeros((),dtype=t.long)))
def experiments():
    x=t.tensor(start(),dtype=t.double)
    a=x.new_tensor(.25);limit=x.new_tensor(.2)
    outputs={'explicit':program(Export('loop'),(x,a)),'scan':program(Export('scan'),(x,a)),
             'while':program(While(),(x,a,limit))}
    try:t.compile(dynamic,backend='eager',fullgraph=True)(x,a,limit)
    except Exception as e:outputs['rejection']=[type(e).__name__,str(e).splitlines()[0]]
    else:outputs['rejection']=None
    for target in (.2,.4,.95):
        y,steps=dynamic(x,a,x.new_tensor(target))
        s,n=While()(x,a,x.new_tensor(target))
        assert n.item()==steps and t.equal(y,s)
        outputs[str(target)]=dict(end=y.tolist(),steps=steps)
    rows=[]
    for flag in (False,True):
        u=x.clone().requires_grad_(flag)
        p=a.clone().requires_grad_()
        y,n=While()(u,p,limit)
        try:g=t.autograd.grad(y[2],p)[0].item()
        except Exception as e:g=[type(e).__name__,str(e).splitlines()[0][:120]]
        rows.append(dict(x_grad=flag,value=y.tolist(),steps=n.item(),da=g))
    outputs['while_grad']=rows
    return outputs

def chunks(x,a,n,block,k=4,stop=False):
    # Full blocks plus explicit tail. Same parameter object crosses each boundary.
    assert k>=1
    for i in range(n//k):
        if stop and i:x=x.detach()
        x=block(x,a)
    return loop(x,a,n%k)

def blocks():
    q={}
    graphs=[]
    def collect(gm,args):
        graphs.append(dict(code=gm.code,inputs=[(list(a.shape),a.requires_grad) for a in args],ops=[n.target.__name__ for n in gm.graph.nodes if n.op=='call_function']))
        return gm.forward
    def body(x,a):return loop(x,a,4)
    seen=t.compile(body,backend=collect,fullgraph=True,dynamic=False)
    aot=t.compile(body,backend='aot_eager',fullgraph=True,dynamic=False)
    for n in (16,18):
        for initial in (False,True):
            for name in ('python','observe','aot','cut'):
                x=t.tensor(start(),dtype=t.double,requires_grad=initial)
                a=x.new_tensor(.25,requires_grad=True)
                fn=seen if name=='observe' else aot
                y=loop(x,a,n) if name=='python' else chunks(x,a,n,fn,stop=name=='cut')
                grad=t.autograd.grad(y[2],(x,a) if initial else (a,),allow_unused=True)
                dx=grad[0].tolist() if initial and grad[0] is not None else None
                expected=transpose(start(),[.25]*n)
                assert trajectory(start(),[.25]*n)[-1]==y.tolist()
                if name!='cut':
                    assert grad[-1].item()==sum(expected['partial'])
                    if initial:assert dx==expected['adjoint'][0]
                q[f'{name}_{n}_{int(initial)}']=dict(da=grad[-1].item(),dx=dx,end=y.tolist(),captures=len(graphs))
    return dict(trials=q,graphs=graphs)
if __name__=='__main__':
    t.set_num_threads(1)
    d=dict(torch=t.__version__,control=experiments(),blocks=blocks())
    write(sys.argv[1],d)
    print(d['control']['while_grad'],len(d['blocks']['graphs']))
