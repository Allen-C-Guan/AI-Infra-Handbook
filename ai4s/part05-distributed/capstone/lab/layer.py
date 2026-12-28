"""An entire forecast starts and ends with x shards, not the intermediate layout."""
from transport import *

def horizontal(x):return x.roll(1,2)+x.roll(-1,2)
def vertical(x):return t.cat((x[:,:1],x[:,:-1]),1)+t.cat((x[:,1:],x[:,-1:]),1)
class Layer:
    def __init__(self,p,data,r,dev,wrong=False):
        self.p=p
        self.rank=r
        self.dev=dev
        self.row=Turn(p,r,1)
        self.ch=Turn(p,r,0)if p.c>=4 else None
        self.vertical=Faces(r,1)
        self.horizontal=Faces(r,2)
        self.basis=Basis(p,r,dev)
        self.dense=Basis(p,None,dev)
        if wrong:self.zero=Basis(p,r,dev,True)
        self.mask=(t.arange(p.w//2+1)<p.k).float().to(dev).view(-1,1)
        u,y,m,w=data
        self.weight=w.float().to(dev)
        self.constant=1/float(m.sum())
        self.alt=1/float(4*p.part(m,r).sum())
        self.data=[p.part(v,r).float().to(dev) for v in (u,y,m)]
    def local(self,z):
        return Project.apply(z,self.mask) if z.requires_grad else fft(z,self.mask)
    def unit(self,z,original,w,layout,method,delay,trace,projection):
        ch=layout=='channel'
        byrow=layout in ('each','stay')
        if ch:
            proj=projection(z)
            lr=horizontal(z)
            ud=vertical(z)
        else:
            faces=self.vertical if byrow else self.horizontal
            with region(trace,'pack'):
                send=faces.pack(original if layout=='lag' else z)
            with region(trace,'post'):ticket=faces.launch(send,method)
            if not delay:
                with region(trace,'wait'):recv=ticket.receive()
            with region(trace,'independent'):
                if byrow:
                    proj=projection(z)
                    lr=horizontal(z)
                else:
                    ud=vertical(z)
                    if layout=='return':proj=self.row(projection(self.row(z)),True)
                    elif layout=='offset':proj=self.zero(z)
                    elif layout in ('partial','lag','detach','average'):proj=self.basis(z,layout=='detach')
                    else:raise KeyError(layout)
            if delay:
                with region(trace,'wait'):recv=ticket.receive()
            with region(trace,'consume'):
                if byrow:ud=faces.add(z,recv)
                else:lr=faces.add(z,recv)
        with region(trace,'update'):
            out=w[0]*z+w[1]*lr+w[2]*ud+w[3]*proj
            if self.p.cross:
                planes=z.sum(0,keepdim=True)
                out=out+(combine(planes)if ch else planes)/(8*self.p.c)
            return out.tanh()
    def run(self,layout,train=False,method='compact',delay=True,trace=False):
        p=self.p
        x,y,m=self.data
        x=x.detach().requires_grad_(train)
        w=self.weight.detach().requires_grad_(train)
        projection=self.dense if layout.endswith("_gemm") else self.local
        layout=layout.removesuffix("_gemm")
        turn=self.row if layout=='stay' else self.ch if layout=='channel' else None
        if layout=='channel':assert turn
        assert not(train and p.every)
        frames=[]
        with region(trace,'enter'):z=turn(x)if turn else x
        for j in range(p.n):
            if layout=='each':z=self.row(z)
            z=self.unit(z,x,w,layout,method,delay,trace,projection)
            if layout=='each':z=self.row(z,True)
            if p.every or j+1==p.n:
                with region(trace,'deliver'):frames.append(turn(z,True) if turn else z)
        if not train:return frames
        norm=self.alt if layout=='average' else self.constant
        loss=(m*(frames[-1]-y).square()).sum()*(.5*norm)
        dx,dw=t.autograd.grad(loss,(x,w))
        # The scalar objective is a report, not an extra loss to differentiate.
        result=t.cat((loss.detach().reshape(1),dw))
        dist.all_reduce(result)
        global_grad=result[1:]
        return [frames[-1].detach(),result[0],dx,global_grad,w.detach()-.25*global_grad]

def compare(got,want,valid=True):
    err=[]
    for u,v in zip(got,want,strict=True):
        z=u.detach().cpu().double()
        assert z.shape==v.shape and t.isfinite(z).all()
        e=float((z-v).abs().max())
        err.append(e)
        if valid:assert e<2e-5,(err,z.shape,z.ravel()[:3],v.ravel()[:3])
    return dict(errors=err,values=[stamp(q)for q in got])

def methods(p):
    return ['return','each','stay','partial','stay_gemm','each_gemm','return_gemm']+(['channel','channel_gemm']if p.c>=4 else [])
