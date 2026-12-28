"""A paper example and an independent orientation test for every delivered segment."""
from plan import *
def toy():
    x=t.tensor([[2,-1,1,2,0,-1,1,3]],dtype=t.float64)
    y=t.tensor([[3,1,-2,2]],dtype=t.float64)
    w=t.zeros(1,24,dtype=t.float64)
    for i,v in {0:1,1:2,2:1,3:-1,4:1,8:2,12:1,16:1,18:2,20:1,22:1}.items():w[0,i]=v
    return x,y,w

def permute(z,shapes,src,dst):
    return z.index_select(1,t.tensor(order(shapes,src,dst),device=z.device))
def transform(q,Q,ir):
    return q@action(ir,Q,q.device,q.dtype).T
def invariant_test(fn,q,tol=1e-10):
    x,y,w=q;z=fn(*q);report={}
    p=t.arange(len(x)-1,-1,-1,device=x.device)
    report['shuffle']=diff(fn(x[p],y[p],w[p]),z[p],tol,tol)
    for name,Q in matrices().items():
        l,r,v=spec()
        actual=fn(transform(x,Q,l),transform(y,Q,r),w)
        want=transform(z,Q,v)
        report[name]=diff(actual,want,tol,tol)
    return report
def sum_control(p,q,z):
    # Fixed features, the same weight shared between two requests.
    x,y,w=q
    x=t.cat([x,2*x]);y=y.expand(2,-1);w=w.detach().requires_grad_()
    fn=Indexed(p)
    r=fn(x,y,w.expand(2,-1))
    grad=t.autograd.grad(r[:,0].sum(),w)[0]
    feedback=t.zeros_like(r);feedback[:,0]=1
    per=fn.free(2,x,y,feedback)
    diff(grad,per.sum(0,keepdim=True),1e-12,1e-12)
    return dict(per=per[:,16].tolist(),total=grad[0,16].item())
def lesson():
    t.set_default_dtype(t.float64)
    p=compile_table();pi=compile_table(layout='ir')
    ref=native();q=toy();x,y,w=q;z=ref(*q)
    index=Indexed(p);v=Segments(p)(*q)
    check_all((index(*q),v),(z,z),1e-11)
    assert abs(z[0,0].item()-(1.5+math.sqrt(3)/2))<1e-10
    t.testing.assert_close(z[0,11:14],t.tensor([2.,-1.,-2.]))
    instructions=[dict(input=[a.i_in1,a.i_in2],output=a.i_out,shape=list(a.path_shape),
        multiplier=a.path_weight,trainable=a.has_weight)for a in ref.instructions]
    # cuEquivariance's descriptor has component-major storage for representation segments.
    _,sx,sy,sz=p['segments']
    xi=permute(x,sx,'mul','ir');yi=permute(y,sy,'mul','ir');zi=permute(z,sz,'mul','ir')
    op=description().polynomial
    back,mapIO=op.backward([True,True,True],[True])
    labels=mapIO((['w','x','y'],['z']),lambda s:'d'+s)
    assert labels==(['w','x','y','dz'],['dw','dx','dy'])
    args=[d.numpy()for d in (w,xi,yi)]
    numpy_z=t.from_numpy(op(*args)[0])
    expected=gradients(Indexed(pi),(xi,yi,w))
    deriv=back(*args,zi.detach().numpy())
    checks=check_all((numpy_z,*(t.from_numpy(v)for v in deriv)),(zi,expected[3],expected[1],expected[2]),1e-10)
    controls=samples(p,7);gold=gradients(ref,controls)
    geometric={};checks7={}
    for k,fn in [('library',ref),('out',index),('input',Indexed(p,group=0)),('segment',Segments(p))]:
        geometric[k]=invariant_test(fn,controls)
        checks7[k]=check_all(gradients(fn,controls),gold,1e-10)
    # Changing only the output basis. Q for the following layer must change as well.
    Q=matrices()['oblique']
    mat=action(spec()[2],Q)
    syms=t.eye(19);syms[[3,4]]=syms[[4,3]]
    truth=ref(*controls)
    swapped=truth@syms.T
    correct=truth@mat.T@syms.T
    old=swapped@mat.T
    adjusted=swapped@(syms@mat@syms.T).T
    t.testing.assert_close(adjusted,correct)
    nerr=(swapped.norm(dim=-1)-truth.norm(dim=-1)).abs().max().item()
    assert nerr<1e-12 and (correct-old).abs().max().item()>1e-4
    frame={}
    for name,R in matrices().items():
        a,b,c=spec()
        u=ref(transform(x,R,a),transform(y,R,b),w)
        diff(u,transform(z,R,c),1e-10,1e-10)
        frame[name]=u.tolist()
    return dict(plan=p,ir_plan=pi,signature=signature(p),summary=report(p),instructions=instructions,
        weights=ref.weight_numel,description=str(ref),inputs=[v.tolist()for v in q],result=z.tolist(),
        frames=frame,internal=[xi.tolist(),yi.tolist(),zi.tolist()],native_backward=labels,numpy=checks,
        backward_paths=[len(s.paths)for _,s in back.operations],orientation=geometric,errors=checks7,
        wrong_basis=dict(norm=nerr,component=diff(old,correct,None)[0],fixed=diff(adjusted,correct)[0]),
        shared=sum_control(p,q,z))
if __name__=='__main__':save(sys.argv[1],lesson())
