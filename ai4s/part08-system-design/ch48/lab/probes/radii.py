"""Exploration. Share evaluations at equal radii, never a value between different times."""
import port as P
from port import *
class RadialPlan:
    def __init__(self,n,dev):
        v=t.arange(n,dtype=t.int64)
        k=t.minimum(v,n-v)
        x,y,z=t.meshgrid(k,k,k,indexing='ij')
        distinct,index=t.unique(x*x+y*y+z*z,sorted=True,return_inverse=True)
        self.length=len(distinct)
        self.rad=(distinct.double().sqrt()*(2/n)).to(dev,t.float32)
        self.index=index.flatten().to(dev)
        self.n=n
    def eval(self,theta,a):
        return spline(theta,a,self.rad).index_select(0,self.index).view((self.n,)*3)
def measure(src,dev,sync,n,seed):
    ts=now();p=RadialPlan(n,dev);sync();setup=(now()-ts)/1000
    args=tensors(src,dev);theta=args[2]
    exact= n==src['n']
    if exact:c=fixed(n,dev)
    else:
        i=t.fft.fftfreq(n,dtype=t.double)
        x,y,z=t.meshgrid(i,i,i,indexing='ij')
        r=(2*(x*x+y*y+z*z).sqrt()).to(dev,t.float32)
        w=t.randn((n,n,n),generator=t.Generator().manual_seed(seed)).to(dev)/n**1.5
    def sample(mode):
        obj=p if mode=='shared'else RadialPlan(n,dev)if mode=='fresh'else None
        if exact:
            # The replacement is local to this serial experiment process.
            P.spline=spline if obj is None else lambda q,a,rad:obj.eval(q,a)
            try:return execute(args,n,c,1)
            finally:P.spline=spline
        y=spline(theta,.5,r)if obj is None else obj.eval(theta,.5)
        z=(y*w).sum()
        return [y.detach(),t.cat([v.flatten()for v in t.autograd.grad(z,theta)])]
    ref=[cpu(x)for x in sample('dense')]
    rng=random.Random(seed+n);keys=['dense','shared','fresh'];records=[]
    for i in range(-2,7):
        rng.shuffle(keys);row={}
        for mode in keys:
            sync()
            if dev!='cpu':t.npu.reset_peak_memory_stats()
            ts=now();out=sample(mode);sync();dt=(now()-ts)/1000
            mem=t.npu.max_memory_allocated()if dev!='cpu'else None
            diffs=[gap(v,y)for v,y in zip(out,ref,strict=True)]
            assert all(math.isfinite(v)for v in diffs)
            row[mode]=[dt,mem,diffs]
        records.append(row)
    return dict(n=n,kind='terminal'if exact else 'filter and pullback',seed=seed,setup=setup,
                groups=p.length,index_bytes=p.index.nbytes,warm=records[:2],rows=records[2:])
if __name__=='__main__':
    dev,sync,meta=configure('--npu'in sys.argv)
    target=Path(sys.argv[2]).resolve();target.mkdir()
    root=Path(sys.argv[1]).resolve();os.chdir(target)
    source=root/'bridge8.json';src=json.loads(source.read_text())
    rows=[]
    for n in [8,32,64]:
        r=measure(src,dev,sync,n,src['seed'])
        print(n,r['groups'],max(max(z[2])for row in r['rows']for z in row.values()),flush=True)
        rows.append(r)
    with (target/'result.json').open('x')as f:
        json.dump(dict(trials=rows,source=sha(source),script=sha(Path(__file__)),config=meta),f,allow_nan=False)
