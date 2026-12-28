"""Second timing scope: full CPU request, ordered or shuffled edge input already at the producer."""
from pathlib import Path
import torch,json,sys
from measure import bench,paired
from message import Message,features,edges,rollout,reference

def reorder(ij,n,k):
    src,dst=ij
    # This key is unique only for our directed ring. It recreates the trusted producer order.
    key=dst*k+(src-dst).remainder(n)-1
    return ij.index_select(1,key.argsort())

def experiment(n,d,k):
    model=Message();x,w=features(n,d)
    rand=edges(n,k,'random')
    fixed=edges(n,k,'sorted')
    assert torch.equal(reorder(rand,n,k),fixed)
    def serve(path):
        cur=x.clone()
        ij=reorder(rand,n,k) if path=='sort_now' else (rand if path=='random' else fixed)
        mode='split' if path=='split' else 'cat'
        history=rollout(lambda z:model(z,ij,w,mode),cur,k)
        # Consumer owns a copy. Required check detects nonfinite outputs, not scientific quality.
        publish=history.clone()
        if not torch.isfinite(publish).all().item():raise ValueError('nonfinite')
        return publish
    cases={k:lambda k=k:serve(k) for k in ('random','sort_now','ready','split')}
    z=bench(cases,1,310+d,21)
    target=rollout(lambda x:reference(x,w.double(),k),x.double(),k)
    err={name:(target-fn().double()).abs().flatten(1).amax(1).tolist()for name,fn in cases.items()}
    assert all(max(v)<1.e-6 for v in err.values())
    z['err']=err
    z['pairs']={a+'-'+b:paired(z['raw_us'][a],z['raw_us'][b])
                for a,b in [('random','ready'),('random','sort_now'),('ready','split')]}
    return z

if __name__=='__main__':
    torch.set_num_threads(1)
    with torch.inference_mode():
        rec={str(d):experiment(512,d,8)for d in [16,64]}
    with Path(sys.argv[1]).open('x')as f:json.dump(rec,f,indent=1)
    print({d:{k:round(s[1],2)for k,s in z['q_us'].items()}for d,z in rec.items()})
