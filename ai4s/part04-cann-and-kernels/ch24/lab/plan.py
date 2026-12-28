"""Small, checked compiler for a fixed kind of dense-multiplicity O(3) tensor product."""
from clocks import *
import cuequivariance as cue
from cuequivariance import descriptors
from e3nn import o3
from collections import Counter
import itertools

def spec(scale=1):
    assert isinstance(scale,int)and 1<=scale<=16
    return [f'{2*scale}x0e + {2*scale}x1o','1x0e + 1x1o',
            f'{2*scale}x0e + {3*scale}x1o + {scale}x1e + {scale}x2e']

def native(scale=1):
    return o3.FullyConnectedTensorProduct(*spec(scale),shared_weights=False,internal_weights=False)

def description(scale=1):
    return descriptors.fully_connected_tensor_product(*(cue.Irreps('O3',z)for z in spec(scale)))

def address(shapes,seg,mul,component,layout):
    d,m=shapes[seg]
    if not(0<=mul<m and 0<=component<d):raise IndexError('outside segment')
    if layout not in ('mul','ir'):raise ValueError('layout')
    return sum(a*b for a,b in shapes[:seg])+(mul*d+component if layout=='mul'else component*m+mul)

def order(shapes,src,dst):
    indices=[0]*sum(d*m for d,m in shapes)
    for a,(d,m)in enumerate(shapes):
        for u in range(m):
            for i in range(d):indices[address(shapes,a,u,i,dst)]=address(shapes,a,u,i,src)
    assert sorted(indices)==list(range(len(indices)))
    return indices

def compile_table(scale=1,layout='mul'):
    desc=description(scale)
    (operation,stp),=desc.polynomial.operations
    assert str(stp.subscripts)=='uvw,iu,jv,kw+ijk'
    assert all(s.layout==cue.ir_mul for s in (*desc.inputs,*desc.outputs))
    segs=[[[int(v)for v in seg]for seg in arg.segments]for arg in stp.operands]
    weights,sx,sy,sz=segs
    widths=[int(q.size)for q in stp.operands]
    rows=[];paths=[]
    for n,path in enumerate(stp.paths):
        si,s,t0,dst=map(int,path.indices)
        u,v,w=weights[si]
        base=sum(math.prod(r)for r in weights[:si])
        di,dj,dk=path.coefficients.shape
        assert [sx[s],sy[t0],sz[dst]]==[[di,u],[dj,v],[dk,w]]
        terms=[]
        for ii,jj,kk in np.argwhere(path.coefficients!=0.):
            i,j,k=map(int,(ii,jj,kk));c=float(path.coefficients[i,j,k])
            terms.append([i,j,k,c])
            for h,l,z in itertools.product(range(u),range(v),range(w)):
                rows.append([address(sx,s,h,i,layout),address(sy,t0,l,j,layout),
                             base+(h*v+l)*w+z,address(sz,dst,z,k,layout),c,n])
        paths.append(dict(segments=[si,s,t0,dst],offset=base,weight=[u,v,w],
                          angular=[di,dj,dk],fixed=terms))
    dims=widths[1:3]+[widths[0],widths[3]]
    assert len({tuple(row[:4])for row in rows})==len(rows)
    for i,m in enumerate(dims):
        assert set(r[i]for r in rows)==set(range(m))
    return dict(spec=spec(scale),subscripts=str(stp.subscripts),layout=layout,
        dims=dims,segments=segs,paths=paths,rows=rows)

def report(p):
    g=p['rows']
    def degree(slot):
        hits=Counter(row[slot]for row in g)
        return [hits[i]for i in range(p['dims'][slot])]
    def stats(slot):
        ordered=sorted(g,key=lambda r:r[slot]);out={}
        for n in (4,8,16):
            chunks=[ordered[i:i+n]for i in range(0,len(g),n)]
            out[n]=[sum(len({r[j]for r in chunk})for chunk in chunks)for j in range(4)]
        return out
    return dict(count=len(g),paths=[sum(r[-1]==j for r in g)for j in range(len(p['paths']))],
            degree=[degree(i)for i in range(4)],by_input=stats(0),by_output=stats(3))

def signature(p):
    return sha(json.dumps(p,sort_keys=True,separators=(',',':')).encode())

def indices(rows,dev,dtype):
    idx=t.tensor([r[:4]for r in rows],dtype=t.int64).t().contiguous()
    coef=t.tensor([r[4] for r in rows],dtype=dtype)
    return idx.to(dev),coef.to(dev)

class Indexed:
    def __init__(self,plan,dev='cpu',dtype=t.float64,group=3):
        self.widths=plan['dims']
        self.index,self.c=indices(sorted(plan['rows'],key=lambda r:r[group]),dev,dtype)
    def free(self,axis,*inputs):
        n=inputs[0].size(0)
        args=[v.index_select(1,self.index[i]) for i,v in zip((i for i in range(4)if i!=axis),inputs,strict=True)]
        products=args[0]*args[1]*args[2]*self.c
        return products.new_zeros((n,self.widths[axis])).index_add_(1,self.index[axis],products)
    def __call__(self,x,y,w):return self.free(3,x,y,w)

class Segments:
    """Retain one contraction per path. Inputs and outputs can use either local layout."""
    def __init__(self,plan,dev='cpu',dtype=t.float64):
        self.specs=plan['segments'];self.layout=plan['layout']
        self.starts=[[sum(math.prod(z)for z in p[:j]) for j in range(len(p))] for p in self.specs]
        self.program=[]
        for p in plan['paths']:
            c=t.zeros(p['angular'],dtype=dtype)
            for i,j,k,v in p['fixed']:c[i,j,k]=v
            self.program.append((p['segments'],c.to(dev)))
    def __call__(self,x,y,w):
        def read(arg,n,seg):
            shape=self.specs[n][seg]
            if n and self.layout=='mul':shape=shape[::-1]
            value=arg.narrow(1,self.starts[n][seg],math.prod(shape)).reshape(-1,*shape)
            return value.transpose(1,2)if n and self.layout=='mul'else value
        outputs=[None]*len(self.specs[3])
        for (si,u,v,z),c in self.program:
            q=t.einsum('eiu,ejv,ijk,euvw->ekw',read(x,1,u),read(y,2,v),c,read(w,0,si))
            outputs[z]=q if outputs[z]is None else outputs[z]+q
        return t.cat([(a.transpose(1,2)if self.layout=='mul'else a).flatten(1) for a in outputs],1)

def samples(p,n=13,seed=24):
    gen=t.Generator().manual_seed(seed)
    return tuple(t.randn(n,m,dtype=t.float64,generator=gen)*.25 for m in p['dims'][:3])
def convert(values,dev='cpu',dtype=t.float64):
    return tuple(v.to(device=dev,dtype=dtype)for v in values)
def check_all(ys,zs,tol=2e-5):
    return [diff(y,z,tol,tol)for y,z in zip(ys,zs,strict=True)]
def gradients(fn,data):
    args=[v.detach().requires_grad_()for v in data]
    z=fn(*args)
    g=t.autograd.grad(z.square().sum()/2,args,create_graph=True)
    gg=t.autograd.grad(sum(v.square().sum()for v in g),args)
    return (z,*g,*gg)
def matrices():
    a=t.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]],dtype=t.float64)
    b=t.diag(t.tensor([-1.,1.,1.],dtype=t.float64))
    c=t.tensor([[1.,2.,2.],[2.,1.,-2.],[-2.,2.,-1.]],dtype=t.float64)/3
    return {'turn':a,'mirror':b,'oblique':c,'inversion':-t.eye(3,dtype=t.float64)}
def action(irreps,Q,dev='cpu',dtype=t.float64):
    mat=o3.Irreps(irreps).D_from_matrix(Q)
    return mat.to(dev,dtype)
