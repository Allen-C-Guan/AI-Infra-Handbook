"""Revisit a fixed graph. Include migration and the return to the original distribution."""
from motion import Transfer
from exchange import *
import scipy.sparse as sp

def chain(g,x,depths):
    a=sp.csr_matrix((g.weight.astype(np.float64),(g.dst,g.src)),shape=(g.n,g.n))
    result={};z=x.numpy().astype(np.float64)
    for i in range(1,max(depths)+1):
        z=.5*z+a@z
        if i in depths:result[i]=t.from_numpy(z.copy())
    return result
def compare(x,gold):
    v=x.detach().cpu().double()
    assert v.shape==gold.shape and t.isfinite(v).all()
    diff=float((v-gold).abs().max())
    assert diff<2e-5,diff
    return diff
def repeat(op,x,iters):
    for _ in range(iters):x=op(x)
    return x

def run(i,n,dev,p,seed,sync):
    hardware=dev!='cpu'
    m=8192 if hardware else 1024
    c=(256 if '--wide'in sys.argv else 64) if hardware else 32
    depths=[1,4,16,64]if hardware else [1,4,16]
    grid=ring(m)
    # A positive mean of neighbors with a self connection. Repeated inputs stay bounded.
    g=Graph(m,grid.src,grid.dst,(.5/grid.degree()[grid.dst]).astype(np.float32))
    x=features(m,c)[0]
    oracle=chain(g,x,depths)
    equal_owner=choose(g,'node')
    balanced=choose(g,'edges')
    old=np.flatnonzero(equal_owner==i);new=np.flatnonzero(balanced==i)
    me=x[old].to(dev);there=x[new].to(dev)
    def init_keep():
        return Operator(g,build(g,equal_owner),i,dev)
    def init_move():
        dest=choose(g,'edges')
        return Operator(g,build(g,dest),i,dev),Transfer(equal_owner,dest,i,dev),Transfer(dest,equal_owner,i,dev)
    stay=init_keep()
    work,put,recover=init_move()
    equal(put(me),x[new]);equal(recover(there),x[old])
    def move(steps,parts):
        op,entry,leave=parts
        return leave(repeat(op,entry(me),steps))
    probes=dict(init_keep=init_keep,init_move=init_move,send=lambda:put(me),back=lambda:recover(there),
                keep_step=lambda:stay(me),next_step=lambda:work(there))
    starts=clocks(probes,sync,seed,13,2)
    cases={}
    for step in depths:
        pool=dict(keep=lambda:repeat(stay,me,step),move=lambda:move(step,(work,put,recover)),
                  new_keep=lambda:repeat(init_keep(),me,step),new_move=lambda:move(step,init_move()),
                  redo=lambda:repeat_fresh(step,init_keep,me))
        # Bound the deliberately expensive control to the two short windows.
        if step>4:del pool['redo']
        times=clocks(pool,sync,seed+step,9 if hardware else 5,2)
        errors={k:compare(f(),oracle[step][old]) for k,f in pool.items()}
        cases[str(step)]=dict(times=times,errors=errors,shape=list(oracle[step][old].shape))
        print(i,step,flush=True)
    return dict(cases=cases,start=starts,shape=[m,c],moved=int((equal_owner!=balanced).sum()),
        source=put.source,dest=put.dest,persist=[stay.persistent(),work.persistent()],
        version=signature(g,build(g,equal_owner)))
def repeat_fresh(k,init,x):
    for _ in range(k):x=init()(x)
    return x
if __name__=='__main__':trial(run)
