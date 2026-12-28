"""Can a correctly shaped stale trajectory pass a mean check? CPU only."""
from candidate import t,workload,execute,sha
import json,sys
def examine():
    args,ref,_=workload(459,8,'dynamic','cpu')
    _,p,_,ver=args
    old=execute('cache',(*args[:3],(0,)*8))
    wrong=ref.clone();wrong[3]=wrong[3].roll(1,dims=0)
    missing=ref[1:].clone()
    def compare(y):
        if ref.shape!=y.shape:return dict(status='shape',frames=len(y))
        d=(y.double()-ref.double()).abs()
        z=d.amax((1,2))
        a=int((z>0).nonzero()[0].item())
        index=(d[a]>0).nonzero()[0].tolist()
        row=(a,*index)
        means=(y.double().mean(-1)-ref.double().mean(-1)).abs().amax()
        return dict(status='content',first=[a+1,*index],expected=ref[row].item(),observed=y[row].item(),
                    maxima=z.tolist(),max_member_mean=means.item(),field=sha(y))
    out=dict(stale=compare(old),permuted=compare(wrong),missing=compare(missing))
    assert out['stale']['max_member_mean']==0
    return out
if __name__=='__main__':
    with open(sys.argv[1],'x')as f:json.dump(examine(),f,indent=1)
