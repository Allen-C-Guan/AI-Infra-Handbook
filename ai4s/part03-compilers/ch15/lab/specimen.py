"""Inputs, an independent derivative oracle, and the executable contract of a bucket."""
from pathlib import Path
import numpy as np
import json,itertools,hashlib,sys,re,os
import torch as t
from cylinder import frames,mesh,record
def load(path):return json.loads(Path(path).read_text())
def dump(path,x):
    with Path(path).open('x')as f:json.dump(x,f,indent=1,allow_nan=False)
def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()
def scope(x):
    if isinstance(x,t.Tensor):
        return dict(size=[str(v)for v in x.shape],stride=[str(v)for v in x.stride()],
                    dtype=str(x.dtype),device=str(x.device),offset=x.storage_offset(),grad=x.requires_grad)
    return dict(symbol=str(x),kind=type(x).__name__)
def graph(gm):
    return dict(code=gm.code,nodes=[dict(name=n.name,op=n.op,inputs=[u.name for u in n.all_input_nodes],
        args=str(n.args),example=scope(n.meta['example_value']) if 'example_value'in n.meta else None)
        for n in gm.graph.nodes])
BOOK=load(Path(__file__).with_name('inventory.json'))
SPEC=BOOK['records']
K=('static','auto','dynamic','marked','bucket')
def extract(file,root):
    """Validate the public object, store compact read-only inputs locally, no need for TensorFlow."""
    root.mkdir()
    if file:
        with file.open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==BOOK['sha256']
        count=0
        for j,d in enumerate(frames(file)):
            assert record(j,d)==SPEC[j]
            p,faces,u,v=mesh(d)
            np.savez(root/f'{j}.npz',p=p,i=u.astype(np.int64),j=v.astype(np.int64))
            count+=1
        assert count==len(SPEC)==100
    else:
        for k,r in enumerate(SPEC):
            n,e=r['nodes'],r['edges']
            # Independent shape-only fixture. Not original coordinates or a physical mesh.
            rng=np.random.default_rng(4300+k)
            p=rng.integers(-32,33,(n,2)).astype('float32')/32
            dst=np.arange(e,dtype=np.int64)%n
            src=(dst+rng.integers(1,n,size=e,dtype=np.int64))%n
            np.savez(root/f'{k}.npz',p=p,i=src,j=dst)
    dump(root/'source.json',dict(source='public'if file else 'surrogate',count=len(SPEC),sha256=BOOK['sha256']if file else None))
def validate(p,i,j):
    if p.ndim!=2 or p.shape[1]!=2 or p.dtype!=t.float32:raise ValueError('coordinates')
    if i.ndim!=1 or j.shape!=i.shape or i.dtype!=t.long or j.dtype!=t.long:raise ValueError('ids')
    if any(x.device.type!='cpu' for x in (p,i,j)):raise ValueError('host')
    if not t.isfinite(p).all():raise ValueError('nonfinite')
    if any(((x<0)|(x>=len(p))).any() for x in (i,j)):raise ValueError('range')
def inputs(root,num=7):
    source=load(root/'source.json')['source']
    def read(k):
        with np.load(root/f'{k}.npz',allow_pickle=False)as f:
            x=tuple(t.from_numpy(f[s])for s in ('p','i','j'))
        p,i,j=x;validate(*x)
        r=SPEC[k]
        assert (len(p),len(i))==(r['nodes'],r['edges'])
        if source=='public':
            assert digest(p.numpy())==r['pos_sha']
            assert digest(np.stack([i.numpy(),j.numpy()]).astype('<i4'))==r['edge_sha']
        return x
    return [read(k)for k in range(num)]
def geometry(p,i,j):
    d=p.index_select(0,i)-p.index_select(0,j)
    return d.square().sum(1,keepdim=True)
def work(p,i,j):
    return p.new_zeros((p.shape[0],1)).index_add(0,j,geometry(p,i,j))
def weighted(p,i,j,scale):
    return work(p,i,j)*scale
def reference(args):
    # Double precision by indexed accumulation, with distinct upstream weights.
    p,i,j=[x.detach().cpu().numpy()for x in args]
    d=p.astype('float64')[i]-p.astype('float64')[j]
    value=np.zeros((len(p),1))
    np.add.at(value[:,0],j,(d*d).sum(1))
    w=((np.arange(len(p))%7)-3).astype('float64')[:,None]
    g=np.zeros_like(p,dtype='float64')
    np.add.at(g,i,2*d*w[j]);np.add.at(g,j,-2*d*w[j])
    return tuple(t.from_numpy(x).float()for x in (value,w,g))
def compatible(y,ref):
    t.testing.assert_close(y,ref,rtol=3e-5,atol=1e-6)
    return (y-ref).abs().max().item()if y.numel()else 0.
CAP=((1920,11008),(2112,12032))
def capacity(n,e):
    if n<0 or e<0 or (n==0 and e):raise ValueError('domain')
    for a,b in CAP:
        if n<=a and e<=b:return a,b
    raise ValueError('no capacity')
def pack(p,i,j,size=None):
    # Inputs have already passed host validation. All unused endpoints really are invalid.
    n=len(p);e=len(i)
    a,b=capacity(n,e)if size is None else size
    if a<n or b<e or a<1 or b<1 or e!=len(j):raise ValueError('undersized')
    pp=t.cat((p,p.new_full((a-n,2),77.)))
    src=t.cat((i,i.new_full((b-e,),-1)))
    dst=t.cat((j,j.new_full((b-e,),a+999)))
    mask=t.cat((i.new_ones(e,dtype=t.bool),i.new_zeros(b-e,dtype=t.bool)))
    return pp,src,dst,mask
def padded(p,i,j,active):
    src=t.where(active,i,0)
    dst=t.where(active,j,0)
    h=geometry(p,src,dst)
    return p.new_zeros((p.shape[0],1)).index_add(0,dst,t.where(active[:,None],h,0.))
def call(op,mode,args,ready=None):
    if mode=='bucket':
        n=len(args[0])
        return op(*(pack(*args)if ready is None else ready))[:n]
    return op(*args)
def prepare(mode,items):
    if mode=='marked':
        for p,i,j in items:
            for v in (p,i,j):t._dynamo.mark_dynamic(v,0)
def make(mode,backend,full=True):
    return t.compile(padded if mode=='bucket'else work,fullgraph=full,backend=backend,
        dynamic={'static':False,'auto':None,'dynamic':True,'bucket':False,'marked':None}[mode])
if __name__=='__main__':extract(Path(sys.argv[2])if len(sys.argv)>2 else None,Path(sys.argv[1]))
