"""Capacity is planned in two dimensions, with a separate test for the false slots."""
from specimen import *
from observe import toy
def up(x,q):return ((x+q-1)//q)*q
def sizes():
    items=[(r['nodes'],r['edges'])for r in SPEC]
    def plan(by,fit):
        cells={}
        for n,e in items[:fit]:
            k=by(n,e)
            N,E=cells.get(k,(0,0))
            cells[k]=(max(n,N),max(e,E))
        return cells
    def tally(rows):
        return dict(n=sum(a for a,_ in rows),e=sum(b for _,b in rows),unique=len(set(rows)))
    result=dict(real=tally(items),policy={})
    strategies={'one':lambda n,e:CAP[1], 'chosen':capacity,
          'both':lambda n,e:(up(n,64),up(e,256)), 'node_only':lambda n,e:(up(n,64),CAP[1][1]),
          'edge_only':lambda n,e:(CAP[1][0],up(e,256))}
    for name,fn in strategies.items():
        allocated=[fn(n,e)for n,e in items]
        assert all(a>=n and b>=e for (n,e),(a,b)in zip(items,allocated))
        result['policy'][name]=dict(**tally(allocated),rows=allocated)
    for tag,fn in [('node',lambda n,e:up(n,64)),('edge',lambda n,e:up(e,256))]:
        learned=plan(fn,60)
        decisions=[]
        for i,(n,e)in enumerate(items[60:],60):
            k=fn(n,e)
            if k not in learned:why='unknown bin'
            else:
                a,b=learned[k]
                why='ok' if (n<=k and e<=b if tag=='node'else n<=a and e<=k)else 'other axis overflows'
            decisions.append([i,n,e,k,why])
        result[tag]=dict(fit=learned,rest=decisions)
    return result

def check_unit(fn,data,size):
    p,i,j=data;validate(p,i,j)
    a,b=size
    pp,src,dst,mask=pack(p,i,j,size)
    pp.requires_grad_()
    y=fn(pp,src,dst,mask)
    gold,w,dx=reference(data)
    grad,=t.autograd.grad(y[:len(p)],pp,w)
    assert not y[len(p):].count_nonzero() and not grad[len(p):].count_nonzero()
    return dict(n=len(p),e=len(i),capacity=size,valid=int(mask.sum()),y_error=compatible(y[:len(p)],gold),
                grad_error=compatible(grad[:len(p)],dx),pad_gradient=grad[len(p):].count_nonzero().item())
def compare(items,backend=None):
    t._dynamo.reset()
    records=[]
    def op(gm,values):
        records.append(graph(gm))
        if backend=='capture':return gm.forward
        from torch._dynamo.backends.registry import lookup_backend
        return lookup_backend('inductor')(gm,values)
    fn=t.compile(padded,backend=op,fullgraph=True,dynamic=False)if backend else padded
    samples=[(toy(n,e),(8,12))for n,e in [(0,0),(1,0),(1,1),(3,2),(4,3),(5,12),(8,11)]]
    samples+=[(x,capacity(len(x[0]),len(x[1])))for x in items]
    checked=[check_unit(fn,*args)for args in samples]
    return dict(cases=checked,graphs=records)
def reject():
    p,i,j=toy(3,2);bad={}
    for name,fn in [('no fit',lambda:capacity(2010,12500)),('no vertices',lambda:capacity(0,1)),
                    ('too small',lambda:pack(p,i,j,(3,1))),('negative',lambda:validate(p,i-1,j)),
                    ('past',lambda:validate(p,i,j+3)),('type',lambda:validate(p,i.int(),j)),
                    ('finite',lambda:validate(p*float('inf'),i,j))]:
        try:fn()
        except ValueError as e:bad[name]=str(e)
        else:raise AssertionError(name)
    return bad
def offset_demo():
    # A zero-distance message alone cannot test omission of the contribution mask.
    p,i,j=toy(4,3)
    pp,s,d,m=pack(p,i,j,(8,12))
    source=t.where(m,s,0);dest=t.where(m,d,0)
    values=geometry(pp,source,dest)
    def reducer(h):return h.new_zeros((8,1)).index_add(0,dest,h).flatten()[:4].tolist()
    return dict(plain=reducer(values),control=reducer(t.where(m[:,None],values,0.)),
       biased=reducer(values+1),correct=reducer(t.where(m[:,None],values+1,0.)))
def main(root,out,lower):
    t.set_num_threads(1)
    os.environ['TORCHINDUCTOR_CACHE_DIR']=str(out.resolve().with_suffix('.cache'))
    all_data=inputs(root,100)
    z=dict(source=load(root/'source.json'),capacity=sizes(),reject=reject(),bias=offset_demo(),
           eager=compare(all_data),capture=compare(all_data[:7],'capture'))
    if lower:z['inductor']=compare(all_data[:7],'inductor')
    print(z['bias'],z['reject'],[(k,len(q['graphs']))for k,q in z.items()if 'graphs'in q],flush=True)
    dump(out,z)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),'--lower'in sys.argv)
