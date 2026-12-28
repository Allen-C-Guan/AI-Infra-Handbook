"""A controlled change of readout separates direct and feedback-dependent second derivatives."""
from fusion import *

def boundary(q,op,quadratic=True,freeze=False):
    z=op(*edge_values(q))
    if freeze and z.requires_grad:z.register_hook(lambda g:g.detach())
    u=z.new_zeros(len(q.pos),19).index_add_(0,q.dst,z)
    e=(u[:,0]-.3*u[:,1]).sum()
    if quadratic:e=e+.125*u.square().sum()
    return e,u

def main(root,dev,wait,seed):
    assert dev!='cpu'
    t.set_default_dtype(t.float64)
    ref=native();q=system()
    ops={'joint':Joined(sys.argv[3],True),'recursive':Engine(sys.argv[3],True)}
    q1=q.on(dev,t.float32);cases={};jobs={}
    for quadratic,freeze,name in [(False,False,'linear'),(True,False,'regular'),(True,True,'cut')]:
        f=lambda p:boundary(p,ref,quadratic,False)
        goal=request(f,q,'train')
        case=cases[name]=dict(energy=goal[0].item(),expected=goal[2][0,18].item(),ops={})
        for k,op in ops.items():
            op.history.clear()
            fn=lambda p,op=op,v=quadratic,c=freeze:boundary(p,op,v,c)
            jobs[name+'_'+k]=lambda fn=fn:request(fn,q1,'train')
            ys=jobs[name+'_'+k]()
            check_all(ys[:2],goal[:2])
            check=diff(ys[2],goal[2],None)
            if freeze:assert check[0]>.001
            else:assert check[0]<1e-5
            case['ops'][k]=dict(calls=op.history[:],gradient=ys[2][0,18].item(),error=check,
                answer=check_all(ys[:2],goal[:2]))
            print(k,name,len(op.history),check,flush=True)
    for op in ops.values():op.history=None
    return dict(cases=cases,events=profile(jobs,root/'trace',3,seed))
if __name__=='__main__':serial(main)
