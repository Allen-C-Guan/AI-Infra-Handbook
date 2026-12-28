"""Additional comparison after the original trials, limited to fixed linear inference on 48 cells."""
from pathlib import Path
import sys
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from plate import *
from bench import compare_order
from time import perf_counter_ns as now

def make(kind,theta,g):
    if kind not in ('native','static'):raise ValueError('not a fixed linear update')
    basis=t.eye(48,dtype=t.double)
    # Row-vector convention: row i of H is the response to a unit value in cell i.
    return one(basis,theta,g,kind,'index')
def powers(h):
    z=h;all_steps=[h]
    for _ in range(31):
        z=z@h
        all_steps.append(z)
    return t.cat(all_steps,dim=1)
def apply(x,operator):
    return (x@operator).view(len(x),32,48).transpose(0,1).contiguous()
def repeated(x,h):
    values=[]
    for _ in range(32):
        x=x@h;values.append(x)
    return t.stack(values)
def solve(src):
    x=analytic()[0].view(1,48)
    g=mesh();q={}
    for kind in ['native','static']:
        w=None if kind=='native'else t.tensor(src['weights'][kind],dtype=t.double)
        start=now();h=make(kind,w,g);end=now();r=powers(h);stop=now()
        ref=roll(x,w,g,kind,'index',32,False)
        jobs={'index':lambda:roll(x,w,g,kind,'index',32),
              'mat':lambda:repeated(x,h),'powers':lambda:apply(x,r),
              'new_mat':lambda:repeated(x,make(kind,w,g)),
              'new_powers':lambda:apply(x,powers(make(kind,w,g)))}
        bench=compare_order(jobs,src['seed'],ref)
        another=analytic(order=2,amplitude=-.55)[0].view(1,48)
        err=(apply(another,r)-roll(another,w,g,kind,'slots',32)).abs().max().item()
        area=DT/g.inv
        q[kind]=dict(matrix=digest(h),table=digest(r),extra=err,shape=list(r.shape),
             balance=(h@area-area).abs().max().item(),constant=(h.sum(0)-1).abs().max().item(),
             prep=[(end-start)/1000,(stop-end)/1000],cost=bench)
    try:make('dynamic',None,g)
    except ValueError as e:q['rejected']=str(e)
    else:raise AssertionError('nonlinear path reached')
    return q
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    t.set_num_threads(1)
    with Path(sys.argv[2]).open('x')as f:json.dump(solve(json.loads(Path(sys.argv[1]).read_text())),f,separators=(',',':'))
