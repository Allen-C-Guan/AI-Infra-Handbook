"""One-rule intervention, independently of native code generation."""
from split import *
from torch._inductor.decomposition import repeat_interleave_Tensor
from itertools import product
def main(path):
    t.set_num_threads(1)
    a={}
    rules={t.ops.aten.repeat_interleave.Tensor:repeat_interleave_Tensor}
    for p in ('cut','default'):
        for e in (3,5):
            for enabled in (True,False):
                keys=['tail','last','wrong','short'] if e==3 else [(4,5,2,t.long)]
                v=probe('dual',p,keys,decomp=rules if enabled else {})
                a[p+str(e)+'-'+str(enabled)]=v
                print(p,e,enabled,v['graphs']['fw']['ops'],v['graphs']['bw']['ops'],
                      [r['stage'] for r in v['attempts']],flush=True)
    samples={}
    for k in ('tail','last','short','wrong','empty'):
        x,i,n=fixture(k)
        c=n.cumsum(0)
        pos=t.arange(len(i))
        h=t.searchsorted(c,pos,right=True)
        idx=repeat_interleave_Tensor(n,len(i))
        assert t.equal(idx,h.clamp(max=len(n)-1))
        samples[k]=dict(lengths=n.tolist(),cdf=c.tolist(),queries=pos.tolist(),upper=h.tolist(),ids=idx.tolist())
    # Hold destinations fixed. All candidates have nonnegative lengths and the same sum.
    x,i,_=fixture()
    valid=[];passed=[];silent=[]
    grad=t.tensor(reference(x,i,t.zeros(4))['dx'])
    for row in product(range(4),repeat=4):
        if sum(row)!=3:continue
        n=t.tensor(row)
        try:check(x,i,n,4)
        except ValueError:pass
        else:valid.append(row)
        xx=x.clone().requires_grad_()
        y=dual(xx,i,n);y.backward()
        assert y.item()==45
        if xx.grad.equal(grad):passed.append(row)
        else:silent.append(row)
    dump(path,dict(intervention=a,samples=samples,valid=valid,numerical=passed,wrong=silent))
if __name__=='__main__':main(sys.argv[1])
