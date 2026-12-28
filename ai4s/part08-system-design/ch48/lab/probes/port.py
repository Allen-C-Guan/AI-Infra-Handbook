"""FP32 transfer trial. Same input and output contract as the binary64 JAX program."""
from pathlib import Path
import os,sys,json,hashlib,math,random,platform
from time import perf_counter_ns as now
import torch as t
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def cpu(z):return z.detach().cpu()
def gap(a,b):
    a=cpu(a).double();b=t.as_tensor(b,dtype=t.float64)
    assert a.shape==b.shape and a.isfinite().all()
    return (a-b).abs().max().item()
def tensors(src,dev,dt=t.float32):
    x,v,test=(t.tensor(src[k],dtype=dt,device=dev)for k in ['x','v','test'])
    params=src['params']
    p=tuple(t.tensor(params[k][j],dtype=dt,device=dev)for k in sorted(params)for j in ['b','w'])
    return (x.requires_grad_(),v.requires_grad_(),tuple(q.requires_grad_()for q in p),test)
def knots(theta,clock):
    b0,w0,b1,w1,b2,w2,b3,w3=theta
    h=t.sin(clock*w0[0]+b0)
    u=t.sin((w1*h[:,None]).sum(0)+b1)
    values=(w2*u[:,None]).sum(0)+b2
    intervals=t.softmax((w3*u[:,None]).sum(0)+b3,0).cumsum(0)
    return t.cat([values.new_zeros(1),values]),t.cat([intervals.new_zeros(4),intervals,intervals.new_ones(3)])
def spline(theta,time,rad):
    c,u=knots(theta,time)
    z=(rad/math.sqrt(3)).clamp(0,1-1e-4).reshape(-1)
    # The knots are sorted. Count the entries <= z, including the repeated zeros.
    k=(z[:,None]>=u).to(t.int32).sum(-1)-1
    take=lambda a,m:a.index_select(0,m)
    d=[take(c,k+j-3) for j in range(4)]
    for r in range(1,4):
        for j in range(3,r-1,-1):
            left=take(u,k+j-3);right=take(u,k+j+1-r)
            alpha=(z-left)/(right-left)
            d[j]=d[j-1]*(1-alpha)+d[j]*alpha
    return d[-1].reshape_as(rad)
def fixed(n,dev,dt=t.float32):
    # Fixed spectral and corner constants are staged once per run.
    q=t.fft.fftfreq(n,dtype=t.double)*2*t.pi
    k=t.stack(t.meshgrid(q,q,q,indexing='ij'))
    kk=k.square().sum(0)
    sensor=(8*k.sin()-(2*k).sin())/6
    inv=t.where(kk>0,1/kk.clamp_min(1e-40),0.)
    corner=t.tensor([[a,b,c]for a in [0,1]for b in [0,1]for c in [0,1]],dtype=dt,device=dev)
    return corner,(kk.sqrt()/t.pi).to(dev,dt),(sensor*inv).to(dev,dt)
def table(x,n,corner):
    cell=x.floor()
    w=1.;idx=0
    for j in range(3):
        bit=corner[:,j];d=x[:,j,None]-cell[:,j,None]
        idx=idx*n+(cell[:,j,None]+bit).long().remainder(n)
        w=w*t.where(bit>0,d,1-d)
    return idx.reshape(-1),w
def local(x,n,c):
    ix,w=table(x,n,c)
    rho=x.new_zeros(n**3).index_add(0,ix,w.reshape(-1)).view(n,n,n)
    return ix,w,rho
def mult(y,k):
    pair=t.view_as_real(y)
    return t.view_as_complex(t.stack([-pair[...,1]*k,pair[...,0]*k],-1))
def stage(x,theta,a,constants,n,batch,show=False):
    c,rad,sensor=constants
    ix,w,rho=local(x,n,c)
    f=spline(theta,a,rad)
    q=t.fft.fftn(rho,dim=(-3,-2,-1))
    z=mult(q,sensor*(1+f))
    if batch:
        field=t.fft.ifftn(z,dim=(-3,-2,-1)).real
    else:
        field=t.stack([t.fft.ifftn(z[j],dim=(-3,-2,-1)).real for j in range(3)])
    out=(field.reshape(3,-1).index_select(1,ix).view(3,-1,8)*w).sum(-1).T
    return [rho,f,field,out]if show else out
def execute(args,n,constants,batch):
    x,v,t0,test=args
    y,u=x,v;h=1/16
    for time in (.5,.5625):
        a=stage(y,t0,time,constants,n,batch)
        b=stage(y+.5*h*u,t0,time+.5*h,constants,n,batch)
        y,u=y+h*(u+.5*h*a),u+h*b
    loss=(test[0]*y.sin()+.5*test[1]*u).sum()/math.sqrt(n**3)
    grads=t.autograd.grad(loss,(x,v,*t0))
    return [z.detach()for z in (loss,y,u,grads[0],grads[1],t.cat([g.reshape(-1)for g in grads[2:]]))]
def brief(tensor):return {'shape':list(tensor.shape),'values':cpu(tensor).tolist()}
def compare(src,dev,sync):
    n=src['n'];q=tensors(src,dev);c=fixed(n,dev)
    param_count=sum(p.numel()for p in q[2]);assert param_count==576
    print('begin',dev,n,flush=True)
    with t.no_grad():
        ix,w,rho=local(q[0],n,c[0]);sync()
        print('deposit',float(rho.sum()),flush=True)
        gain=spline(q[2],.5,c[1]);sync()
        print('filter',float(gain.abs().max()),flush=True)
        steps=stage(q[0],q[2],.5,c,n,True,True);sync()
        print('forward',n,flush=True)
        ref=tensors(src,'cpu',t.double);const=fixed(n,'cpu',t.double)
        d=stage(ref[0],ref[2],.5,const,n,False,True)
        errs=[gap(v,r)for v,r in zip(steps,d,strict=True)]
        assert max(errs)<3e-4,errs
    result={};gen=random.Random(src['seed']+n)
    for batch in (False,True):
        val=execute(q,n,c,batch);sync()
        e=[gap(x,y)for x,y in zip(val,src['output'],strict=True)]
        result[str(int(batch))]=dict(errors=e,output=[brief(r)for r in val])
        print('gradient',batch,e,flush=True)
        assert max(e)<3e-4
    order=[0,1];rows=[]
    for _ in range(-2,7):
        gen.shuffle(order);trial={}
        for k in order:
            sync()
            if dev!='cpu':t.npu.reset_peak_memory_stats()
            start=now()
            values=execute(q,n,c,k);sync()
            us=(now()-start)*.001
            mem=t.npu.max_memory_allocated()if dev!='cpu'else None
            trial[str(k)]=[us,mem,[gap(x,y)for x,y in zip(values,src['output'],strict=True)]]
        rows.append(trial)
    return dict(n=n,seed=src['seed'],errors=errs,results=result,warm=rows[:2],rows=rows[2:])
def configure(card):
    if not __debug__:raise RuntimeError('assertions required')
    t.set_num_threads(1)
    info=dict(script=sha(Path(__file__)),torch=t.__version__,revision=t.version.git_version,
              device='cpu',python=platform.python_version(),cpus=sorted(os.sched_getaffinity(0)))
    if not card:return 'cpu',lambda:None,info
    import torch_npu as ext
    physical=os.environ.get('ASCEND_RT_VISIBLE_DEVICES','')
    assert physical.isdigit() and t.npu.device_count()==1
    t.npu.set_device(0)
    assert '950DT'in t.npu.get_device_name(0)
    t.npu.matmul.allow_hf32=False
    info.update(physical=int(physical),device=t.npu.get_device_name(0),ext=ext.__version__,egit=ext.version.git_version)
    return 'npu:0',t.npu.synchronize,info
if __name__=='__main__':
    root=Path(sys.argv[1]).resolve();output=Path(sys.argv[2]).resolve();output.mkdir();os.chdir(output)
    dev,sync,info=configure('--npu'in sys.argv)
    for n in (4,8):
        p=root/f'bridge{n}.json';src=json.loads(p.read_text())
        z=compare(src,dev,sync);z.update(config=info,source=sha(p))
        with (output/f'port{n}.json').open('x')as f:json.dump(z,f,separators=(',',':'),allow_nan=False)
        print('complete',dev,n,flush=True)
