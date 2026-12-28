"""A differentiable synthetic graph layer. Fixed connectivity, changing geometry and radial weights."""
from plan import *

class Graph(NamedTuple):
    pos:t.Tensor
    features:t.Tensor
    anchor:t.Tensor
    src:t.Tensor
    dst:t.Tensor
    theta:t.Tensor
    target:t.Tensor
    def on(self,dev,dtype):
        return Graph(*(v.to(dev,dtype if v.is_floating_point()else v.dtype) for v in self))
    def change(self,Q):
        return self._replace(pos=self.pos@Q.T,target=self.target@Q.T)
    def relabel(self,p,edge):
        inv=t.argsort(p)
        return Graph(self.pos[p],self.features[p],inv[self.anchor[p]],inv[self.src[edge]],
                     inv[self.dst[edge]],self.theta,self.target[p])
    def leaves(self):
        return self._replace(pos=self.pos.detach().requires_grad_(),theta=self.theta.detach().requires_grad_())
    def info(self):return {k:info(x)for k,x in zip(self._fields,self)}

def system(n=7,degree=3,frame=0):
    assert 2<=n<=1048576 and 0<degree<n
    g=t.Generator().manual_seed(61)
    def rand(*s):return t.randn(*s,dtype=t.float64,generator=g)
    pos=rand(n,3)*.5+frame*.04*rand(n,3)
    features=rand(n,2)*.3;anchor=t.arange(n).roll(-1)
    dst=t.arange(n).repeat_interleave(degree)
    src=(dst+t.arange(1,degree+1).repeat(n))%n
    p=t.randperm(len(src),generator=g)
    return Graph(pos,features,anchor,src[p],dst[p],rand(3,24)*.12,rand(n,3)*.2)

def prepare(q):
    p=q.pos
    x=t.cat((q.features,p-p.mean(0),p.index_select(0,q.anchor)-p),dim=1)
    d=p.index_select(0,q.src)-p.index_select(0,q.dst)
    square=d.square().sum(-1,keepdim=True)
    s=1/(1+square)
    y=t.cat((t.ones_like(s),d*(square+.125).rsqrt()),1)
    w=t.cat((t.ones_like(s),s,s.square()),1)@q.theta
    return x,y,w

def edge_values(q):
    x,y,w=prepare(q)
    return x.index_select(0,q.src),y,w

def output(z,q):
    z=z.new_zeros(len(q.pos),z.size(-1)).index_add_(0,q.dst,z)
    e=(z[:,0]-.3*z[:,1]+.125*z.square().sum(-1)).sum()
    return e,z
def layer(q,fn,read=None):
    x,y,w=prepare(q)
    z=fn(x.index_select(0,q.src),y,w) if read is None else read(x,y,w)
    return output(z,q)
def request(fn,q,level):
    if level=='energy':
        with t.no_grad():return (fn(q)[0],)
    if level not in ('force','train'):raise ValueError(level)
    a=q.leaves()
    e,_=fn(a)
    f=-t.autograd.grad(e,a.pos,create_graph=level=='train')[0]
    if level=='force':return e,f
    cost=(f-a.target).square().sum()/2
    g=t.autograd.grad(cost,a.theta)[0]
    return e,f,g
def central(fn,q,h=1e-5):
    e,f,g=request(fn,q,'train')
    i=int(f.abs().argmax());j=int(g.abs().argmax())
    ep=t.zeros_like(q.pos);ep.view(-1)[i]=h
    et=t.zeros_like(q.theta);et.view(-1)[j]=h
    def cost(sign):
        val=request(fn,q._replace(theta=q.theta+et*sign),'force')[1]
        return (val-q.target).square().sum()/2
    l=fn(q._replace(pos=q.pos+ep))[0]
    r=fn(q._replace(pos=q.pos-ep))[0]
    fd=(r-l)/(2*h);gd=(cost(1)-cost(-1))/(2*h)
    return dict(h=h,force=[i,f.flatten()[i].detach().item(),float(fd)],
                mixed=[j,float(g.flatten()[j]),float(gd)])

def exercise(fn,cpu,dev,dtype,tol):
    eq=lambda q:request(fn,q.on(dev,dtype),'train')
    q=cpu;reference=eq(q)
    controls={}
    for k,Q in matrices().items():
        e,f,g=reference
        controls[k]=check_all(eq(q.change(Q)),(e,f@Q.to(dev,dtype).T,g),tol)
    e,f,g=reference
    controls['shift']=check_all(eq(q._replace(pos=q.pos+.71)),reference,tol)
    gen=t.Generator().manual_seed(210)
    order=t.randperm(len(q.pos),generator=gen);edge=t.randperm(len(q.dst),generator=gen)
    controls['renumber']=check_all(eq(q.relabel(order,edge)),(e,f.index_select(0,order.to(dev)),g),tol)
    return controls
def oracle(cpu):
    a=native()
    return request(lambda q:layer(q,a),cpu,'train')
def controls():
    t.set_default_dtype(t.float64);q=system()
    op=native();fn=lambda q:layer(q,op)
    ref=oracle(q)
    def detach(a):
        x,y,w=edge_values(a)
        return output(op(x,y.detach(),w.detach()),a)
    short=request(detach,q,'force')
    assert diff(*[v[0]for v in (short,ref)])[0]<1e-12
    p=compile_table()
    idx=Indexed(p)
    value=central(fn,q)
    for name in ('force','mixed'):
        i,g,fd=value[name];assert abs(g-fd)<1e-7
    xx,yy,ww=edge_values(q);new=system(frame=1)
    nx,ny,nw=edge_values(new)
    delayed=output(idx(nx,yy,ww),new)[0]
    truth=fn(new)[0]
    assert (delayed-truth).abs().item()>1e-5
    return dict(input={name:v.tolist()for name,v in zip(q._fields,q)},ref=[v.tolist()for v in ref],
        erroneous_force=diff(short[1],ref[1],None),same_energy=diff(short[0],ref[0])[0],
        changed=[float(fn(q)[0]),float(truth),float(delayed)],
        geometry=exercise(fn,q,'cpu',t.float64,1e-9),central=value,
        total_force=ref[1].sum(0).tolist())
if __name__=='__main__':save(sys.argv[1],controls())
