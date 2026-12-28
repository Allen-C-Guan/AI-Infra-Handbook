"""cuEquivariance reference descriptors, torch gradients and two invalid transformations."""
from problem import *
from importlib.metadata import version
import numpy as np,copy,opt_einsum as oe
import cuequivariance as cue
from cuequivariance.segmented_polynomials.evaluate import compute_last_operand
def segments(c):
    d=cue.SegmentedTensorProduct.from_subscripts('i,j,k+ijk')
    d.add_path(None,None,None,c=c.copy())
    d.add_path(0,0,0,c=c*2)
    d.add_path(None,0,0,c=c.copy())
    d.add_path(1,0,0,c=-c)
    d.add_path(0,None,0,c=c*.5)
    d.assert_valid()
    return d
def contract(d,x,y):
    return sum(t.einsum('bi,bj,ijk->bk',x[:,3*i:3*i+3],y[:,3*j:3*j+3],t.from_numpy(p.coefficients.copy()))
               for p in d.paths for i,j,k in [p.indices] if k==0)
def ledger(d):
    return [dict(index=list(p.indices),sha=digest(p.coefficients.tobytes()),norm=float(np.linalg.norm(p.coefficients)))for p in d.paths]
def run():
    rep=cue.SO3(1)
    c,=cue.clebsch_gordan(rep,rep,rep)
    assert c.shape==(3,3,3)
    x=np.array([[1.,2.,3.,-1.,4.,2.],[-1.,1.,3.,2.,-2.,1.]])
    y=np.array([[0.,3.,1.,1.,-1.,1.],[3.,0.,2.,-1.,0.,2.]])
    base=segments(c)
    src=ledger(base)
    ref=compute_last_operand(base,x,y)
    # Keep the original separate and test whether this release edits coefficient buffers.
    working=copy.deepcopy(base)
    reduced=working.consolidate_paths()
    before=compute_last_operand(working,x,y)
    delta=float(np.max(np.abs(before-ref)))
    assert src==ledger(base)
    a=t.tensor(x,requires_grad=True);b=t.tensor(y,requires_grad=True)
    def test(d):
        z=compute_last_operand(d,x,y)
        np.testing.assert_allclose(z,ref,atol=1e-12,rtol=1e-12)
        r=contract(d,a,b)
        np.testing.assert_allclose(r.detach().numpy(),ref,atol=1e-12)
        return [r,*t.autograd.grad(r.square().sum(),(a,b))]
    assert len(reduced.paths)==2
    errors=compare(test(reduced),test(base),1e-12,1e-12)
    # A common rotation on all vectors in the same orthonormal basis.
    rot=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    rotate=lambda x:(x.reshape(-1,3)@rot.T).reshape(x.shape)
    cov=float(np.max(np.abs(compute_last_operand(reduced,rotate(x),rotate(y))-rotate(ref))))
    assert cov<1e-12
    # Change the storage convention on operand 0 only. Its coefficient axis must follow.
    perm=[1,0,2]
    x1=x.reshape(-1,3)[:,perm].reshape(x.shape)
    wrong=compute_last_operand(reduced,x1,y)
    moved=compute_last_operand(segments(c[perm].copy()),x1,y)
    np.testing.assert_allclose(moved,ref,atol=1e-12)
    assert np.max(np.abs(wrong-ref))>1
    # Shared contraction plan vs shared results.
    expr=oe.contract_expression('bi,bj,ijk->bk',(2,3),(2,3),c.shape,optimize='greedy')
    terms=[expr(x[:,3*i:3*i+3],y[:,3*j:3*j+3],p.coefficients)for p in reduced.paths for i,j,k in [p.indices]]
    np.testing.assert_allclose(sum(terms),ref,atol=1e-12)
    assert not np.allclose(terms[0],terms[1])
    # The same numerical coefficient can belong to two distinct parameters.
    gains=t.tensor([1.,1.],requires_grad=True)
    separate=t.autograd.grad((2*gains[0]+3*gains[1]),gains)[0]
    tied=t.autograd.grad((2+3)*gains[0],gains)[0]
    return dict(versions=[version('cuequivariance'),version('opt_einsum')],basis='cue.SO3(1) x SO3(1) -> SO3(1)',
           coefficient=c.tolist(),coeff_sha=digest(c.tobytes()),inputs=[x.tolist(),y.tolist()],
           paths=src,merged=ledger(reduced),after=ledger(working),mutable_difference=delta,
           answer=ref.tolist(),gradient_errors=errors,rotation_error=cov,moved=moved.tolist(),wrong=wrong.tolist(),
           separate=separate.tolist(),tied=tied.tolist(),expr=str(expr),terms=[q.tolist()for q in terms])
if __name__=='__main__':save(sys.argv[1],run())
