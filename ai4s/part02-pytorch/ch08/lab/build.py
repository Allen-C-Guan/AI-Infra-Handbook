"""Probe compile boundaries. An entry is useful only after all parameter gradients and SGD agree."""
from pathlib import Path
import sys,torch as t,json,time,copy
from plans import example,residual,projected,update,result,compare,run

def compile_at(m,order,point,backend):
    if point=='field':
        model=t.compile(m,fullgraph=True,backend=backend,dynamic=False)
        return lambda p:residual(model,p,order)
    if point=='region':
        return t.compile(lambda p:residual(m,p,order),fullgraph=True,backend=backend,dynamic=False)
    if point=='directions':
        return t.compile(lambda p:projected(m,p,order),fullgraph=True,backend=backend,dynamic=False)
    raise ValueError(point)

def capture(label,backend,order):
    t.compiler.reset()
    m,z=example()
    want=run(z,m,'full',37,order)
    stages=[]
    t0=time.perf_counter_ns()
    try:
        fn=compile_at(m,order,label,backend)
        stages.append('wrapper')
        m.zero_grad(set_to_none=True)
        p=z.clone().requires_grad_()
        r=fn(p)
        stages.append('residual')
        loss=r.square().mean()
        loss.backward()
        stages.append('backward')
        with t.no_grad():
            for v in m.parameters():v.add_(v.grad,alpha=-.01)
        stages.append('updated')
        elapsed=time.perf_counter_ns()-t0
        obs=compare(result(m,loss),want)
        return dict(stages=stages,first_ns=elapsed,**obs)
    except Exception as err:
        msg=str(err).strip().splitlines()
        return dict(stages=stages,error=type(err).__name__,reason=[x.replace(str(Path(sys.prefix).parent),'<workspace>')for x in msg[:3]],accepted=False)
def main(dest,backend='aot_eager'):
    t.set_num_threads(1)
    info={}
    for label in ('field','region','directions'):
        for order in (0,1,2):
            value=capture(label,backend,order)
            info[f'{label}-{order}']=value
            print(label,order,value,flush=True)
    with dest.open('x')as f:json.dump(dict(torch=t.__version__,backend=backend,results=info),f,indent=1)
if __name__=='__main__':main(Path(sys.argv[1]))
