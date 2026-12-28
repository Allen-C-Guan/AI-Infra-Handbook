"""A one-edge counterfactual for the captured graph in this fixture only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from path36 import *
import run
def compare(dev,mode,seed):
    fn=lambda x,w,b,u:task((x,w,b,u),dev,mode)
    src=raw(seed)
    gm=make_fx(fn,tracing_mode='real')(*inputs(src,dev,mode))
    node=lambda name:next(n for n in gm.graph.nodes if str(n.target)==name)
    prob=node('aten._softmax.default')
    back=node('aten._softmax_backward_data.default')
    attr=back.args[1]
    assert attr.op=='get_attr' and attr.target=='_tensor_constant0'
    assert t.equal(getattr(gm,attr.target),fn(*inputs(src,dev,mode))['prob'])
    def trial():
        results=[]
        for j in range(4):
            args=inputs(raw(seed+j),dev,mode)
            r=fn(*args);out=gm(*args)
            results.append({k:error(v,r[k])for k,v in out.items()})
        return results
    initial=trial()
    back.replace_input_with(attr,prob)
    gm.graph.lint();gm.recompile()
    control=trial()
    assert max(initial[0].values())==0 and max(initial[1].values())>0
    assert max(max(r.values())for r in control)==0
    return dict(old=attr.name,new=prob.name,user=back.name,initial=initial,control=control)
if __name__=='__main__':
    dev=select(True);seed=int(sys.argv[2])
    save(sys.argv[1],dict(seed=seed,source=sha(Path(__file__).read_bytes()),programs=run.versions(),
         cases={k:compare(dev,k,seed)for k in modes}))
