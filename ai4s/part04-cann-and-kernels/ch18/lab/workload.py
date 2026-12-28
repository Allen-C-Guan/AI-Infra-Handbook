"""A message layer and a separate equal-arithmetic matrix control. FP32, zero base."""
import os,sys,time,random,json,hashlib,statistics,gc
from pathlib import Path
import torch as t
import numpy as np
from address import save,load
# Number of rows, feature width, physical renumbering of sources, destination skew.
CASES={
 'tiny':(64,37,False,False),'small':(512,37,False,False),
 'medium':(2048,37,False,False),'base':(16384,37,False,False),'large':(65536,37,False,False),
 'f32':(16384,32,False,False),'f40':(16384,40,False,False),'f64':(16384,64,False,False),
 'permuted':(16384,37,True,False),'hot':(16384,37,False,True),
 'large_permuted':(65536,37,True,False)}
def describe(v):
    a=v.detach().cpu().contiguous().numpy()
    return dict(shape=list(a.shape),dtype=str(a.dtype),bytes=a.nbytes,sha=hashlib.sha256(a.tobytes()).hexdigest(),
             head=a.reshape(-1)[:6].tolist())
def problem(tag):
    n,f,permute,hot=CASES[tag]
    m=8*n
    gen=np.random.default_rng(1818)
    def r(k):return gen.integers(-8,9,size=(k,64)).astype('float32')[:,:f].copy()/16
    x=r(n)
    dy=r(n)
    w=gen.integers(-4,5,size=(m,1)).astype('float32')/8
    a=gen.integers(-8,9,size=(m//64,64)).astype('float32')/16
    b=r(64)
    e=np.arange(m,dtype=np.int64)
    j=e//8;i=(j+e%8)%n
    if permute:
        # Reassign the same logical source to another physical address.
        order=gen.permutation(n)
        x_new=np.empty_like(x);x_new[order]=x;x=x_new;i=order[i]
    if hot:j[:m//2]=0
    return tuple(t.from_numpy(v)for v in (x,i,j,w,dy,a,b))
def gold(data):
    x,i,j,w,dy,a,b=[v.numpy()for v in data]
    # Independent indexed addition in float64, with explicit adjoints.
    y=np.zeros(x.shape,dtype='float64');dx=np.zeros_like(y)
    h=x[i].astype('float64')
    np.add.at(y,j,w*h)
    adj=dy[j].astype('float64')
    np.add.at(dx,i,w*adj)
    dw=np.einsum('ij,ij->i',adj,h)[:,None]
    return tuple(t.from_numpy(v.astype('float32'))for v in (y,dx,dw,a.astype('float64')@b.astype('float64')))
def contract(data,ref):
    x,i,j,w,dy,a,b=data
    freq=t.bincount(j,minlength=len(x))
    return dict(inputs=[describe(v)for v in data],expected=[describe(v)for v in ref],
          logical_source=describe(x.index_select(0,i)),histogram=[list(p)for p in sorted(__import__('collections').Counter(freq.tolist()).items())],
          edge_flops=2*len(i)*x.shape[1],matmul_flops=2*a.numel()*b.shape[1])
def aggregate(x,i,j,w):
    z=x.index_select(0,i)
    u=z*w
    return t.zeros_like(x).index_add_(0,j,u)
def step(x,i,j,w,dy):
    y=aggregate(x,i,j,w)
    return y,*t.autograd.grad(y,(x,w),dy)
def prepare(data,device):
    x,i,j,w,dy,a,b=[u.to(device)for u in data]
    xg=x.detach().requires_grad_();wg=w.detach().requires_grad_()
    u=x.index_select(0,i)*w
    return dict(gather=lambda:x.index_select(0,i),write=lambda:t.zeros_like(x).index_add_(0,j,u),
                graph=lambda:aggregate(x,i,j,w),matrix=lambda:a@b,train=lambda:step(xg,i,j,wg,dy))
def compare(v,expected):
    if isinstance(v,t.Tensor):v=(v,)
    assert len(v)==len(expected)
    for a,b in zip(v,expected,strict=True):
        a=a.detach().cpu()
        if a.dtype!=b.dtype or not t.equal(a,b):
            raise AssertionError((a.shape,b.shape,a.dtype,b.dtype,float((a-b).abs().max())))
def audit(jobs,data,ref,wait):
    y,dx,dw,mm=ref
    result={}
    for key,g in [('graph',(y,)),('matrix',(mm,)),('train',(y,dx,dw)),('gather',(data[0].index_select(0,data[1]),)),('write',(y,))]:
        begin=time.perf_counter_ns();v=jobs[key]();wait()
        result[key]=(time.perf_counter_ns()-begin)/1000
        compare(v,g);del v
    return result
def context(npu):
    t.set_num_threads(1)
    if npu:
        from tiles import initialise
        ext=initialise()
        return 'npu:0',t.npu.synchronize,dict(device=t.npu.get_device_name(0),extension=ext.__version__,hf32=t.npu.matmul.allow_hf32)
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    return 'cpu',lambda:None,dict(device=os.uname().machine,threads=1)
def main(dst,npu,full):
    dev,wait,about=context(npu)
    rec=dict(torch=t.__version__,rev=t.version.git_version,npu=npu,about=about,cases={})
    for tag in CASES if full else ['tiny','medium','base','permuted','hot']:
        data=problem(tag);truth=gold(data);args=contract(data,truth)
        jobs=prepare(data,dev);wait()
        args['first_audit_us']=audit(jobs,data,truth,wait)
        rec['cases'][tag]=args
        print('OK',tag,args['histogram'],args['expected'][0]['sha'][:10],flush=True)
        del data,truth,jobs
    save(dst,rec)
if __name__=='__main__':main(sys.argv[1],'--npu'in sys.argv,'--full'in sys.argv)
