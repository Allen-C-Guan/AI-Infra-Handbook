"""Independent data, unit arithmetic and hand-computable counterexamples."""
from pathlib import Path
import hashlib,json,math,sys
import torch as t
GiB=1<<30
MiB=1<<20

def save(where,obj):
    with Path(where).open('x')as f:json.dump(obj,f,allow_nan=False,ensure_ascii=False,indent=1)
def load(where):return json.loads(Path(where).read_text())
def sha(v):return hashlib.sha256(v).hexdigest()
def stamp(v):
    v=v.detach().cpu().contiguous()
    return dict(shape=list(v.shape),dtype=str(v.dtype),head=v.flatten()[:5].tolist(),
            sha=sha(v.numpy().tobytes()),bytes=v.numel()*v.element_size())

def divide(n,ranks):
    if type(n)!=int or type(ranks)!=int or n<ranks or ranks<1:raise ValueError('one or more rows per rank')
    q,r=divmod(n,ranks)
    return [i*q+min(i,r) for i in range(ranks+1)]
def bytes_for(h=4096,w=8192,c=16,k=256,parts=2,tile=512):
    """FP32 named tensors only. The submitted forward schedules use two spatial ranks."""
    if any(type(v)!=int or v<=0 for v in [h,w,c,k,parts,tile])or k%parts or parts!=2:
        raise ValueError('two ranks and even hidden width required')
    p=w*4;n=divide(h,parts)[1]
    x=p*h*c;wide=p*h*k;small=p*n*c;big=p*n*k
    u=p*c;v=p*k;weights=8*k*c
    def bill(param,stages):
        return dict(params=param,stages=stages,peak=param+max(stages.values()))
    def tiled(rows,x,k0):
        return bill(weights,dict(project=2*x+p*min(rows,tile)*k0,
             stencil=3*x+(3*u if rows<h else 0)))
    return dict(shape=[h,w,c,k],input=x,hidden=wide,output=x,panel=big,split=small,
           small_row=u,wide_row=v,params=weights,tile=tile,
           live=dict(
            original=bill(weights,dict(project=x+wide,mix=x+2*wide,finish=2*x+wide)),
            local=bill(weights,dict(project=2*x+wide,stencil=3*x)),
            tiled=tiled(h,x,k),
            feature=bill(weights//2,dict(project=2*x+wide//2,stencil=3*x)),
            wide=bill(weights,dict(project=small+big,mix=small+2*big+3*v,finish=2*small+big)),
            slim=bill(weights,dict(project=2*small+big,stencil=3*small+3*u)),
            panel=tiled(n,small,k)))

def mat():
    x=t.tensor([[1.,2.],[2.,-1.]])
    w=t.tensor([[2.,-1.],[-2.,3.]])
    parts=[x[:,i:i+1]@w[i:i+1]for i in (0,1)]
    full=x@w
    assert t.equal(sum(parts),full)
    return dict(x=x.tolist(),w=w.tolist(),parts=[z.tolist()for z in parts],
           full=full.tolist(),before=sum(f.relu()for f in parts).tolist(),after=full.relu().tolist())

def stencil(data,periodic=False):
    # Reference on one rank. No concatenation with a remote slice.
    n=len(data)
    left=[(j-1)%n if periodic else max(0,j-1) for j in range(n)]
    right=[(j+1)%n if periodic else min(n-1,j+1)for j in range(n)]
    return (data[left]+2*data+data[right])/4
def five():
    x=t.tensor([1.,4.,2.,8.,3.])
    y=stencil(x)
    z=stencil(y)
    a,b=x[:3],x[3:]
    bad=t.cat((stencil(a),stencil(b)))
    stale=z.clone()
    stale[2]+=(x[3]-y[3])/4;stale[3]+=(x[2]-y[2])/4
    assert y.sum()==bad.sum()==x.sum()
    return dict(x=x.tolist(),y=y.tolist(),bad=bad.tolist(),second=z.tolist(),
        stale=stale.tolist(),periodic=stencil(x,True).tolist())
def make_grid(shape,frame=0):
    h,w,c,k=shape
    def seq(d,m,s):
        n=t.arange(math.prod(d),dtype=t.long)
        return (((n*(s*2+1)+s+n//7)%m)-m//2).float().reshape(d)/8
    # The input changes with the frame. Both projection matrices are shared.
    return seq((h,w,c),13,3+frame),seq((c,k),11,2),seq((k,c),9,5)
def ref_grid(x,u,v):
    # Direct formula, double, mixing before output projection.
    return (stencil((x.double()@u.double()).relu())@v.double()).float()
def legality():
    x=t.tensor([[1.,-2.],[2.,1.],[3.,-1.],[0.,4.],[1.,0.]])
    v=t.tensor([[1.],[-2.]])
    a=stencil(x)@v
    b=stencil(x@v)
    assert t.equal(a,b)
    gap=stencil(x).relu()@v-stencil((x@v).relu())
    return dict(x=x.tolist(),v=v.tolist(),same=a.flatten().tolist(),gap=gap.flatten().tolist())
def gallery():
    budget=24*GiB
    shapes={'base':(2048,4096,16,256),'resolution':(4096,8192,16,256),'channels':(2048,4096,16,1024)}
    bills={k:bytes_for(*s)for k,s in shapes.items()}
    live=bills['resolution']
    row=live['wide_row'];x=live['input']
    limit=(budget-live['params']-2*x)//row
    assert bytes_for(tile=limit)['live']['tiled']['peak']<=budget<bytes_for(tile=limit+1)['live']['tiled']['peak']
    return dict(bills=bills,budget=budget,max_tile=limit,matrix=mat(),five=five(),move=legality())
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    save(sys.argv[1],gallery())
