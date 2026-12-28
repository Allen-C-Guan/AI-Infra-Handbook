"""Additional fixed-track comparison after the initial design. No coordinate or second derivatives."""
from survey import *
import sys,os
def band(n,p,y,shift,dev):
    m=len(p)
    i=np.floor(p).astype(np.int64);a=p-i;i=i%n;j=(i+1)%n
    def add(i,z):return np.bincount(i,z,n)/m
    y=y-shift
    diag=add(i,(1-a)**2)+add(j,a*a)
    edge=add(i,a*(1-a));b=add(i,(1-a)*y)+add(j,a*y)
    c=np.sum(y*y)/m
    return [allocate(z,dev)for z in (diag,edge,b,c)]+[float(shift)]
def apply(x,q):
    diag,edge,b,c,shift=q
    z=x-shift
    h=diag*z+edge*z.roll(-1)+(edge*z).roll(1)
    delta=h-b
    loss=.5*((z*(delta-b)).sum()+c)
    return [loss,delta]
def bad(dev):
    x0,p,y=small()
    runs={}
    for n in [0,256,4096,65536]:
        x=x0+n;z=y+n
        v=allocate(x,dev)
        direct=truth(x,p,z)
        wrong=numeric(apply(v,band(4,p,z,0,dev)))
        fixed=numeric(apply(v,band(4,p,z,n,dev)))
        assert max(errors(fixed,direct[:2]))<1e-6
        runs[n]=[float(direct[0]),float(wrong[0]),float(fixed[0]),errors(wrong,direct[:2])[1]]
    return runs
def trial(seed,r,dev,sync):
    x,p,y=create(seed,r)
    f=allocate(x,dev).requires_grad_(True)
    yy=allocate(y,dev);pp=allocate(p,dev)
    def make(k):
        if k=='band':return band(len(x),p,y,0,dev)
        return prepared(len(x),p,y,dev,k=='group')
    rng=random.Random(seed+1000*r)
    keys=['band','point','group'];plans={};setup=[]
    for _ in range(9):
        rng.shuffle(keys);row={}
        for k in keys:
            sync();t0=now()
            z=make(k);sync()
            row[k]=(now()-t0)*.001
            plans[k]=z
        setup.append(row)
    def ev(k,z):
        return apply(f.detach(),z) if k=='band'else evaluate(f,z,len(y))
    raw=truth(x,p,y)[:2];rows=[];keys=['direct','band','point','group','newband']
    for _ in range(11):
        rng.shuffle(keys);row={}
        for k in keys:
            sync();t0=now()
            if k=='direct':val=unplanned(f,pp,yy)
            elif k=='newband':val=ev('band',make('band'))
            else:val=ev(k,plans[k])
            z=numeric(val);sync()
            dt=(now()-t0)*.001;d=errors(z,raw)
            assert d[0]<2e-5 and d[1]<1e-6
            row[k]=[dt,d]
        rows.append(row)
    return dict(keys=[label(z)for z in (x,p,y)],setup=setup,rep=r,
        bytes=sum(v.nbytes for v in plans['band'][:-1]),warm=rows[:2],rows=rows[2:])
if __name__=='__main__':
    if not __debug__:raise RuntimeError('keep assertions')
    out=Path(sys.argv[1]).resolve();out.mkdir();os.chdir(out)
    dev='cpu';sync=lambda:None;t.set_num_threads(1)
    cfg=dict(device=dev,torch=t.__version__,script=sha(Path(__file__).read_bytes()),survey=sha((root/'survey.py').read_bytes()))
    if '--npu' in sys.argv:
        import torch_npu
        i=os.environ.get('ASCEND_RT_VISIBLE_DEVICES','')
        assert i.isdigit()and t.npu.device_count()==1
        t.npu.set_device(0);dev='npu:0';sync=t.npu.synchronize
        name=t.npu.get_device_name(0);assert '950DT'in name
        cfg.update(device=name,physical=int(i),ext=torch_npu.__version__)
    a=dict(config=cfg,check=bad(dev),records={})
    for seed in (801,802,803):
        a['records'][seed]=[trial(seed,r,dev,sync)for r in [64,1]]
        print('verified',seed,dev,flush=True)
    with open('result.json','x')as h:json.dump(a,h,allow_nan=False,separators=(',',':'))
