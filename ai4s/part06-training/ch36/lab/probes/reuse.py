"""Test one traced graph with independent inputs. Include constants and receiver edges."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from path36 import *
import run
def reuse(dev,mode,seed):
    one=raw(seed);two=raw(seed+1)
    initial=inputs(one,dev,mode)
    fn=lambda x,w,b,u:task((x,w,b,u),dev,mode)
    gm=make_fx(fn,tracing_mode='real')(*initial)
    attrs={}
    for n in gm.graph.nodes:
        if n.op=='get_attr':
            q=gm
            for name in n.target.split('.'):q=getattr(q,name)
            attrs[n.name]=dict(value=stamp(q),users=[u.name for u in n.users],path=n.target)
    logs={}
    for label,ids in [('same',set()),('x',{0}),('w',{1}),('bias',{2}),('upstream',{3}),('all',{0,1,2,3})]:
        blobs=tuple(two[i]if i in ids else one[i]for i in range(4))
        arg=inputs(blobs,dev,mode)
        y=gm(*arg);v=fn(*arg)
        rows={k:error(a,v[k])for k,a in y.items()}
        eq={k:t.allclose(a,v[k],rtol=1e-4,atol=1e-5)for k,a in y.items()}
        logs[label]=dict(error=rows,ok=eq,prob=stamp(v['prob']),up=stamp((arg[3].float()/arg[3].numel()).to(v['prob'].dtype)))
    return dict(attrs=attrs,logs=logs)
if __name__=='__main__':
    dev=select('--npu'in sys.argv);seed=int(sys.argv[2])
    save(sys.argv[1],dict(source=sha(Path(__file__).read_bytes()),programs=run.versions(),seed=seed,dev=dev,
        cases={k:reuse(dev,k,seed)for k in modes}))
