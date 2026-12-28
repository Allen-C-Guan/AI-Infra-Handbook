"""Failure examples, deployment controls and unmeasured layouts."""
from trials import *
from decisions import submit,choose

def evaluate(root,dev,wait,seed):
    assert dev!='cpu'
    meta=load_bridge(sys.argv[3])
    a,expected=fill(dev,'skew',1,9)
    x,d,h=a[:3]
    ops=candidates(a,'skew')
    cpu=x.cpu()
    cpu[0,0]=t.nan
    # Row 0 has no inputs. A NaN edge belongs to row 1 only.
    nan=cpu.to(dev);bad={}
    for k,v in ops.items():
        col=v(nan).detach().cpu()[:,0]
        bad[k]=t.isnan(col).nonzero().flatten().tolist()
    mixed={}
    for edge in (40,41,87,134,135):
        a0=t.zeros((140,37))
        a0[edge:edge+3,0]=t.tensor([2.**24,1.,-2.**24])
        dev0=a0.to(dev)
        gold=reference((a0,d.cpu(),h.cpu()))[0][:,0].tolist()
        r={k:f(dev0).detach().cpu()[5,0].item()for k,f in ops.items()}
        mixed[str(edge)]=dict(expected=gold[5],by_row=gold,values=r)
    checked={}
    for k,f in ops.items():
        u=example_float(19)
        target=reference((u,d.cpu(),h.cpu()))[0]
        y=f(u.to(dev))
        checked[k]=diff(y,target,1e-4,1e-4)
    # Eager deterministic policy declines this extension. Check the fallback it really chose.
    old=t.are_deterministic_algorithms_enabled()
    try:
        t.use_deterministic_algorithms(True)
        result,tag=dispatch(x,boundaries('skew'))
        verify(result,expected)
        assert tag=='native'
    finally:t.use_deterministic_algorithms(old)
    # CPU rejects malformed metadata before dispatch. External runtime failures would be propagated.
    more=[]
    for width in (1,36,38,40):
        value=x.new_ones((140,width))
        y,kind=dispatch(value,boundaries('skew'))
        assert kind=='native'and t.equal(y.cpu(),t.tensor(PATTERNS['skew'])[:,None].expand(8,width).float())
        more.append([width,kind])
    return dict(meta=meta,nonfinite=bad,cancel=mixed,float_error=checked,deterministic=tag,widths=more)

def example_float(seed):
    rng=t.Generator().manual_seed(seed)
    return t.randn((140,37),generator=rng)*.37
if __name__=='__main__':serial(evaluate)
